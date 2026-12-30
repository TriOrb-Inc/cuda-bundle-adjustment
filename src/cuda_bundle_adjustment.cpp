/*
Copyright 2020 Fixstars Corporation

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http ://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#include "cuda_bundle_adjustment.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "constants.h"
#include "sparse_block_matrix.h"
#include "device_buffer.h"
#include "device_matrix.h"
#include "cuda_block_solver.h"
#include "cuda_linear_solver.h"
#include "robust_kernel.h"

namespace cuba
{

namespace
{

bool is_cuda_ba_trace_enabled()
{
	const char* env_value = std::getenv("TRIORB_CUDA_BA_TRACE");
	return env_value != nullptr && std::string(env_value) == "1";
}

// Relative chi2 gain below which the solve is treated as converged.
// Opt-in: `TRIORB_CUDA_BA_GAIN_THRESHOLD=1e-3` enables it, default is off.
//
// Why it exists. The LM loop has no convergence stop, so it keeps demanding
// improvement from an already-converged problem: rho goes negative, lambda is
// multiplied by nu (2, 4, 8, ... up to maxq times per iteration) and reaches
// ~1e19 within a few iterations. Measured on a real 4-camera local BA: lambda
// climbed to 3.93e19 at iteration 13 and every landmark position came back NaN.
//
// That NaN was a float32 overflow inside `Sym3x3Inv` (see the comment there),
// not an inherent property of large lambda -- the same block inverts fine in
// double, and now inverts fine in float too because the block is scaled before
// the determinant is formed. Keeping lambda out of that range is therefore no
// longer required for correctness; this threshold only bounds how far LM will
// chase a converged problem.
//
// Why it is off by default. It measured *worse* on the one dataset available
// (BOAR-NEDO-01 083033, 3 runs each):
//
//   on  (1e-3): closure 0.3057 m x3 (bit-identical), kf 110, iter p50 12,
//               lambda max 2.57e12
//   off:        closure 0.2754 / 0.2798 / 0.2754 m, kf 112, iter p50 15,
//               lambda max 5.15e24
//
// The 0.030 m gap sits outside the off-run spread (0.0044 m), so the
// regression is real: the tiny high-lambda steps LM takes after nominal
// convergence do buy a little accuracy. The on-runs being bit-identical is a
// genuinely interesting property for load-invariance work, but it needs
// evidence from more datasets before it can justify the accuracy cost.
//
// Formula matches g2o's SparseOptimizerTerminateAction, which stella_vslam
// runs at 1e-3.
// Largest lambda that still survives the narrowing to `Scalar`.
//
// lambda is a double inside the LM loop, but `ScalarCast(lambda)` narrows it
// before it reaches the Hessian diagonal, and the shipping build has
// `Scalar = float`. Past FLT_MAX (3.4e38) the cast yields Inf, the damped
// diagonal becomes Inf, and every block inverse comes back NaN -- measured:
//
//   lambda=1e+38    float=1e+38   diag=1e+38   normalised a_ii=1     ok
//   lambda=3.5e+38  float=inf     diag=inf     normalised a_ii=nan   broken
//
// The loop's own give-up test is `!std::isfinite(lambda)`, which operates on
// the double and so only trips near 1.8e308 -- far too late. Escalation is
// fast enough to cross the gap: one iteration multiplies lambda by up to
// 2^(1+2+...+10) = 2^55 ~ 3.6e16 when every attempt is rejected.
//
// Unlike the gain threshold this is a genuine no-op in normal operation. The
// largest lambda observed on real data is 4.6e11, twenty-seven orders of
// magnitude below the limit; the guard only engages in the runaway case it
// exists for.
//
// The env override exists so the guard can be exercised without rebuilding.
double cuda_ba_max_lambda()
{
	const double representable =
		static_cast<double>(std::numeric_limits<Scalar>::max()) / 2;
	const char* env_value = std::getenv("TRIORB_CUDA_BA_MAX_LAMBDA");
	if (env_value == nullptr)
		return representable;
	try {
		const double parsed = std::stod(env_value);
		return (std::isfinite(parsed) && parsed > 0) ? parsed : representable;
	} catch (...) {
		return representable;
	}
}

// Whether the landmark block inverse is evaluated in double. Default on.
//
// `Scalar` is float in the shipping build, which leaves 7 significant digits.
// Scaling stopped the overflow, but a landmark whose 3x3 block is nearly
// singular (poor triangulation geometry, small lambda) still loses accuracy
// there. Measured on BOAR-NEDO-01 083033, 6 full mapping runs each:
//
//   float   closure median 0.2886 m (range 0.2886-0.3055), solve median 26.5 ms
//   double  closure median 0.2608 m (range 0.2247-0.2608), solve median 29.1 ms
//
// The ranges do not overlap. BA is 6.6% of a mapping run, so the +12.7% inside
// BA is +0.84% end to end. One dataset; not measured on Jetson.
bool cuda_ba_sym3x3_inv_use_double()
{
	const char* env_value = std::getenv("TRIORB_CUDA_BA_SYM3X3_DOUBLE");
	if (env_value == nullptr)
		return true;
	const std::string value(env_value);
	return !(value == "0" || value == "false" || value == "FALSE" ||
		value == "off" || value == "OFF" || value == "no" || value == "NO");
}

double cuda_ba_gain_threshold()
{
	const char* env_value = std::getenv("TRIORB_CUDA_BA_GAIN_THRESHOLD");
	if (env_value == nullptr)
		return 0.0;
	try {
		const double parsed = std::stod(env_value);
		return std::isfinite(parsed) ? parsed : 0.0;
	} catch (...) {
		return 0.0;
	}
}

void trace_cuda_ba(const std::string& message)
{
	if (!is_cuda_ba_trace_enabled())
		return;

	std::cerr << "[cuda_ba] " << message << std::endl;
}

// Joint-solve extrinsics (Option A). Default OFF: extrinsics are treated as
// fixed per-edge constants and routed through q_exts_/t_exts_ exactly as in
// the P1.1 scaffold. When TRIORB_OPTIMIZE_EXTRINSICS_JOINT=1, any unfixed
// extrinsics vertex is appended to verticesP_ after body poses and jointly
// optimized via its own Jacobian contribution.
bool is_joint_ext_optimization_enabled()
{
	const char* env_value = std::getenv("TRIORB_OPTIMIZE_EXTRINSICS_JOINT");
	return env_value != nullptr && std::string(env_value) == "1";
}

} // namespace

static constexpr int EDGE_TYPE_NUM = static_cast<int>(EdgeType::COUNT);

// Joint-mode ext optimization parameters. Prior lambdas are deliberately large
// so the ext degrees of freedom barely move unless strong evidence accumulates.
// Clamp bounds match the CPU-side decoupled solver for parity.
static constexpr double kExtPriorLambdaRot = 1.0e8;
static constexpr double kExtPriorLambdaTrans = 1.0e8;
static constexpr double kExtMaxTranslationPerIter = 0.0005;      // 0.5 mm
static constexpr double kExtMaxRotationPerIter = 0.0017453292519943296;  // 0.1 deg in rad

struct BodyPose
{
	Eigen::Vector3d center;
	Eigen::Quaterniond rotation;
};

using VertexMapP = std::map<int, VertexP*>;
using VertexMapL = std::map<int, VertexL*>;
using VertexMapE = std::map<int, ExtrinsicsVertex*>;
using EdgeSet2D = std::vector<Edge2D*>;
using EdgeSet3D = std::vector<Edge3D*>;
using EdgeSetRelative = std::vector<RelativePoseEdge*>;
using time_point = decltype(std::chrono::steady_clock::now());

static inline time_point get_time_point()
{
	gpu::waitForKernelCompletion();
	return std::chrono::steady_clock::now();
}

static inline double get_duration(const time_point& from, const time_point& to)
{
	return std::chrono::duration_cast<std::chrono::duration<double>>(to - from).count();
}

template <typename T>
static constexpr Scalar ScalarCast(T v) { return static_cast<Scalar>(v); }

template <typename T>
static constexpr int IntCast(T v) { return static_cast<int>(v); }

static Vec5d vectorize(const CameraParams& camera)
{
	Vec5d v;
	v[0] = ScalarCast(camera.fx);
	v[1] = ScalarCast(camera.fy);
	v[2] = ScalarCast(camera.cx);
	v[3] = ScalarCast(camera.cy);
	v[4] = ScalarCast(camera.bf);
	return v;
}

static bool validCalibration(const ExtrinsicsVertex& camera)
{
	const int n = camera.intrinsicDofs;
	const auto& values = camera.intrinsics;
	const auto finite = [](double value) { return std::isfinite(ScalarCast(value)); };
	const auto nonzero = [](double value) { return ScalarCast(value) != 0; };
	return camera.fixed && (n == 2 || n == 3 || n == 4 || n == 8) &&
		ScalarCast(values[0]) > 0 && ScalarCast(values[1]) > 0 &&
		std::all_of(values.begin(), values.end(), finite) &&
		(n != 8 || std::any_of(values.begin() + 4, values.end(), nonzero));
}

/** @brief Implementation of Block solver.
*/
class CudaBlockSolver
{
public:

	enum ProfileItem
	{
		PROF_ITEM_INITIALIZE,
		PROF_ITEM_BUILD_STRUCTURE,
		PROF_ITEM_COMPUTE_ERROR,
		PROF_ITEM_BUILD_SYSTEM,
		PROF_ITEM_SCHUR_COMPLEMENT,
		PROF_ITEM_DECOMP_SYMBOLIC,
		PROF_ITEM_DECOMP_NUMERICAL,
		PROF_ITEM_UPDATE,
		PROF_ITEM_NUM
	};

	struct PLIndex
	{
		int P, L;
		PLIndex(int P = 0, int L = 0) : P(P), L(L) {}
	};

	void clear()
	{
		verticesP_.clear();
		verticesL_.clear();
		baseEdges_.clear();
		qs_.clear();
		ts_.clear();
		cameras_.clear();
		Xws_.clear();
		measurements2D_.clear();
		measurements3D_.clear();
		omegas_.clear();
		edge2PL_.clear();
		edgeFlags_.clear();
		HplBlockPos_.clear();
		q_exts_.clear();
		t_exts_.clear();
		distortions_.clear();
		edge_cameras_.clear();
		relativePoseEdges_.clear();
		relativePoseEdge2P_.clear();
		relativePoseInfos_.clear();
		relativePoseMasks_.clear();
		relativePoseRobustKernelTypes_.clear();
		relativePoseRobustConfigs_.clear();
		relativePoseMeasuredQs_.clear();
		relativePoseMeasuredTs_.clear();
		relativePoseEdge2Hsc_.clear();

		numP_ = numL_ = nedges2D_ = nedges3D_ = nRelativePoseEdges_ = nHplBlocks_ = 0;
		optimizeP_ = optimizeL_ = false;

		// Joint ext optimization bookkeeping (Option A).
		numBody_ = 0;
		numExt_ = 0;
		extJoint_ = false;
		edge2ExtIP_.clear();
		edge_to_ext_dedup_slot_.clear();
		nExtHplBlocks_ = 0;

		// Option 4 Phase 2: deterministic accumulation bookkeeping. The flag
		// itself is owned by the solver via setDeterministicAccum() and is not
		// reset here (callers toggle it before each optimize() call). The
		// pose int64 mirror buffers are re-sized in buildStructure() to match
		// d_Hpp_ / d_bp_.
	}

	void initialize(const VertexMapP& vertexMapP, const VertexMapL& vertexMapL,
		const VertexMapE& vertexMapE,
		const EdgeSet2D& edgeSet2D, const EdgeSet3D& edgeSet3D,
		const EdgeSetRelative& relativePoseEdges, const RobustKernel kernels[])
	{
		trace_cuda_ba(
			"solver initialize begin: pose_vertices=" + std::to_string(vertexMapP.size()) +
			", landmark_vertices=" + std::to_string(vertexMapL.size()) +
			", edges2d=" + std::to_string(edgeSet2D.size()) +
			", edges3d=" + std::to_string(edgeSet3D.size()) +
			", relative_pose_edges=" + std::to_string(relativePoseEdges.size()));
		const auto t0 = std::chrono::steady_clock::now();
		trace_cuda_ba("solver initialize after start timestamp");

		clear();
		trace_cuda_ba("solver initialize after clear");

		verticesP_.reserve(vertexMapP.size());
		verticesL_.reserve(vertexMapL.size());
		baseEdges_.reserve(edgeSet2D.size() + edgeSet3D.size());
		HplBlockPos_.reserve(edgeSet2D.size() + edgeSet3D.size());
		qs_.reserve(vertexMapP.size());
		ts_.reserve(vertexMapP.size());
		Xws_.reserve(vertexMapL.size());
		measurements2D_.reserve(edgeSet2D.size());
		measurements3D_.reserve(edgeSet3D.size());
		omegas_.reserve(edgeSet2D.size() + edgeSet3D.size());
		edge2PL_.reserve(edgeSet2D.size() + edgeSet3D.size());
		edgeFlags_.reserve(edgeSet2D.size() + edgeSet3D.size());
		q_exts_.reserve(edgeSet2D.size() + edgeSet3D.size());
		t_exts_.reserve(edgeSet2D.size() + edgeSet3D.size());
		distortions_.reserve(edgeSet2D.size());
		edge_cameras_.reserve(edgeSet2D.size() + edgeSet3D.size());

		std::vector<VertexP*> fixedVerticesP_;
		std::vector<VertexL*> fixedVerticesL_;
		int numP = 0;
		int numL = 0;

		// assign pose vertex id
		// gather rotations and translations into each vector
		for (const auto& [id, vertexP] : vertexMapP)
		{
			if (vertexP->edges.empty() && vertexP->relativePoseEdges.empty())
				continue;

			if (!vertexP->fixed)
			{
				vertexP->iP = numP++;
				verticesP_.push_back(vertexP);
				qs_.emplace_back(vertexP->q.coeffs().data());
				ts_.emplace_back(vertexP->t.data());
				cameras_.emplace_back(vectorize(vertexP->camera));
			}
			else
			{
				fixedVerticesP_.push_back(vertexP);
			}
		}

		// assign landmark vertex id
		// gather 3D positions into vector
		for (const auto& [id, vertexL] : vertexMapL)
		{
			if (vertexL->edges.empty())
				continue;

			if (!vertexL->fixed)
			{
				vertexL->iL = numL++;
				verticesL_.push_back(vertexL);
				Xws_.emplace_back(vertexL->Xw.data());
			}
			else
			{
				fixedVerticesL_.push_back(vertexL);
			}
		}

		numBody_ = numP;
		intrinsicDofs_ = 0;
		distortionHpl_.clear();
		initialIntrinsics_.clear();
		for (const auto& [id, camera] : vertexMapE)
		{
			if (!camera || !camera->intrinsicDofs) continue;
			const int n = camera->intrinsicDofs;
			if (!validCalibration(*camera) ||
				(intrinsicDofs_ && n != intrinsicDofs_) || !edgeSet3D.empty() || numL == 0)
				throw std::invalid_argument("invalid shared monocular calibration graph");
			intrinsicDofs_ = n;
		}
		extJoint_ = intrinsicDofs_ || is_joint_ext_optimization_enabled();
		verticesEJoint_.clear();

		// Reset iP on every ext vertex so subsequent kernels can quickly detect
		// whether a vertex is currently participating in the joint solve.
		for (const auto& [id, vertexE] : vertexMapE)
		{
			if (vertexE != nullptr) vertexE->iP = -1;
		}

		// In joint mode, append unfixed extrinsics vertices immediately after the
		// active body poses. Their iP lives in [numBody_, numBody_+numExt). They
		// share qs_/ts_/cameras_ layout with body poses so existing device sizing
		// logic applies unchanged, but are tracked separately in verticesEJoint_
		// for write-back (finalize writes them back to ExtrinsicsVertex::q/t).
		int numExt = 0;
		if (extJoint_)
		{
			for (const auto& [id, vertexE] : vertexMapE)
			{
				if (vertexE == nullptr) continue;
				if (intrinsicDofs_ && !vertexE->fixed)
					throw std::invalid_argument("shared calibration requires fixed extrinsics");
				if (vertexE->fixed && !vertexE->intrinsicDofs) continue;
				if (vertexE->edges.empty()) continue;
				// Require at least one connected edge with a non-fixed landmark so
				// the ext iP participates in the Schur complement structure
				// (constructFromVertices only enumerates landmark-shared cross blocks).
				bool hasUnfixedLandmarkEdge = false;
				for (const auto e : vertexE->edges)
				{
					if (e->landmarkVertex() != nullptr && !e->landmarkVertex()->fixed)
					{
						hasUnfixedLandmarkEdge = true;
						break;
					}
				}
				if (!hasUnfixedLandmarkEdge && !intrinsicDofs_) continue;
				if (intrinsicDofs_)
				{
					vertexE->iP = numP;
					verticesEJoint_.push_back(vertexE);
					initialIntrinsics_.emplace(vertexE, vertexE->intrinsics);
					// Additive increments use one Schur block for K and one for distortion.
					// Storing them with the active poses includes them in LM push/pop.
					const double zero[5] = {};
					for (int j = 0; j < (intrinsicDofs_ == 8 ? 2 : 1); ++j)
					{
						qs_.emplace_back(zero);
						ts_.emplace_back(zero);
						cameras_.emplace_back(zero);
						++numP;
						++numExt;
					}
					continue;
				}

				vertexE->iP = numP++;
				verticesEJoint_.push_back(vertexE);
				qs_.emplace_back(vertexE->q.coeffs().data());
				ts_.emplace_back(vertexE->t.data());
				// Dummy camera slot for ext pose; kernels never dereference cameras[iP_ext].
				Vec5d dummyCam;
				dummyCam[0] = 0; dummyCam[1] = 0; dummyCam[2] = 0; dummyCam[3] = 0; dummyCam[4] = 0;
				cameras_.emplace_back(dummyCam);
				numExt++;
			}
		}
		numExt_ = numExt;

		numP_ = numP;
		std::vector<int> masks(numP_, 0);
		bool constrained = false;
		for (int i = 0; i < numBody_; ++i)
		{
			const auto mask = verticesP_[i]->fixedDofMask;
			if (mask > 0x3fU)
				throw std::invalid_argument("invalid pose fixedDofMask");
			masks[i] = static_cast<int>(mask);
			constrained |= mask != 0;
		}
		if (constrained)
			constraints_.masks.assign(numP_, masks.data());
		else if (constraints_.masks.size())
			constraints_.masks.resize(0);
		numL_ = numL;
		optimizeP_ = numP_ > 0;
		optimizeL_ = numL_ > 0;

		// inactive(fixed) vertices are added after active vertices
		for (auto vertexP : fixedVerticesP_)
		{
			vertexP->iP = numP++;
			verticesP_.push_back(vertexP);
			qs_.emplace_back(vertexP->q.coeffs().data());
			ts_.emplace_back(vertexP->t.data());
			cameras_.emplace_back(vectorize(vertexP->camera));
		}

		for (auto vertexL : fixedVerticesL_)
		{
			vertexL->iL = numL++;
			verticesL_.push_back(vertexL);
			Xws_.emplace_back(vertexL->Xw.data());
		}

		for (auto edge : relativePoseEdges)
		{
			if (edge == nullptr || edge->fromVertex == nullptr || edge->toVertex == nullptr)
				continue;
			const auto fromVertex = edge->fromVertex;
			const auto toVertex = edge->toVertex;
			if (fromVertex->iP < 0 || toVertex->iP < 0)
				continue;
			if (fromVertex->fixed && toVertex->fixed)
				continue;

			relativePoseEdges_.push_back(edge);
			Vec4i edgeSlots;
			edgeSlots[0] = fromVertex->iP;
			edgeSlots[1] = toVertex->iP;
			edgeSlots[2] = fromVertex->fixed ? -1 : fromVertex->iP;
			edgeSlots[3] = toVertex->fixed ? -1 : toVertex->iP;
			relativePoseEdge2P_.push_back(edgeSlots);

			Vec2d info;
			info[0] = ScalarCast(edge->rotationInformation);
			info[1] = ScalarCast(edge->translationInformation);
			relativePoseInfos_.push_back(info);
			relativePoseMasks_.push_back(static_cast<int>(edge->residualDofMask));
			relativePoseRobustKernelTypes_.push_back(edge->robustKernelType);
			Vec2d robustConfig;
			robustConfig[0] = ScalarCast(edge->factorWeight);
			robustConfig[1] = ScalarCast(edge->robustDeltaSquared);
			relativePoseRobustConfigs_.push_back(robustConfig);
			relativePoseMeasuredQs_.emplace_back(edge->q_rel.coeffs().data());
			relativePoseMeasuredTs_.emplace_back(edge->t_rel.data());
			relativePoseEdge2Hsc_.push_back(-1);
		}
		nRelativePoseEdges_ = static_cast<int>(relativePoseEdges_.size());

		// Dedup map for ext Hpl block structure. Multiple edges may share the same
		// (iP_ext, iL) pair (same camera observing the same landmark from different
		// keyframes); each dedup slot points to a single Hpl column entry so that
		// multiple edges atomically accumulate into the same Hpl block.
		std::map<std::pair<int,int>, int> ext_dedup_map;

		// gather each edge members into each vector
		int edgeId = 0, nedges2D = 0, nedges3D = 0;
		for (const auto e : edgeSet2D)
		{
			const auto vertexP = e->vertexP;
			const auto vertexL = e->vertexL;

			if (!vertexP->fixed && !vertexL->fixed)
				HplBlockPos_.push_back({ vertexP->iP, vertexL->iL, edgeId });

			if (e->vertexE && (e->vertexE->intrinsicDofs || e->vertexE->iP >= 0))
			{
				auto it = vertexMapE.find(e->vertexE->id);
				if (it == vertexMapE.end() || it->second != e->vertexE)
					throw std::invalid_argument("unregistered camera vertex");
			}
			const bool calibrate = e->vertexE && e->vertexE->intrinsicDofs;
			if (!vertexP->fixed || !vertexL->fixed || calibrate)
			{
				baseEdges_.push_back(e);
				measurements2D_.emplace_back(e->measurement.data());
				omegas_.push_back(ScalarCast(e->information));
				edge2PL_.push_back({ vertexP->iP, vertexL->iL });
				edge_cameras_.emplace_back(vectorize(e->hasCamera ? e->camera : vertexP->camera));
				uint8_t flag = makeEdgeFlag(vertexP->fixed, vertexL->fixed);

				// Per-edge extrinsics: prefer vertexE if present (P1.1 scaffold),
				// else fall back to per-edge q_ext/t_ext.
				if (e->vertexE != nullptr)
				{
					q_exts_.emplace_back(e->vertexE->q.coeffs().data());
					t_exts_.emplace_back(e->vertexE->t.data());
				}
				else if (e->hasExtrinsics)
				{
					q_exts_.emplace_back(e->q_ext.coeffs().data());
					t_exts_.emplace_back(e->t_ext.data());
				}
				else
				{
					// Identity quaternion: [0, 0, 0, 1], zero translation.
					const double identity_q[4] = { 0.0, 0.0, 0.0, 1.0 };
					const double zero_t[3] = { 0.0, 0.0, 0.0 };
					q_exts_.emplace_back(identity_q);
					t_exts_.emplace_back(zero_t);
				}

				// Joint ext bookkeeping: record iP_ext and dedup Hpl slot when the
				// connected extrinsics vertex participates in the joint solve.
				// Default EDGE_FLAG_FIXED_E is set unless we establish an ext slot.
				flag |= EDGE_FLAG_FIXED_E;
				const auto cameraSlot = [&](int row) {
					if (row < 0 || vertexL->fixed) return -1;
					const auto key = std::make_pair(row, vertexL->iL);
					auto [it, inserted] = ext_dedup_map.emplace(key, static_cast<int>(ext_dedup_map.size()));
					if (inserted)
						HplBlockPos_.push_back({ row, vertexL->iL, -1 });
					return it->second;
				};
				const int iPExt = e->vertexE ? e->vertexE->iP : -1;
				if (iPExt >= 0)
					flag &= static_cast<uint8_t>(~EDGE_FLAG_FIXED_E);
				const int extDedupSlot = cameraSlot(iPExt);
				if (intrinsicDofs_ == 8)
					distortionHpl_.push_back(iPExt >= 0 ? cameraSlot(iPExt + 1) : -1);
				edgeFlags_.push_back(flag);
				edge2ExtIP_.push_back(iPExt);
				edge2HscPE_.push_back(-1);
				edge_to_ext_dedup_slot_.push_back(extDedupSlot);

				// Per-edge distortion coefficients (Kannala-Brandt equidistant model).
				{
					Vec4d dist;
					if (calibrate)
					{
						const auto& k = e->vertexE->intrinsics;
						for (int i = 0; i < 4; ++i)
						{
							edge_cameras_.back()[i] = ScalarCast(k[i]);
							dist[i] = ScalarCast(k[4 + i]);
						}
					}
					else if (e->hasDistortion) {
						dist[0] = ScalarCast(e->distortion[0]);
						dist[1] = ScalarCast(e->distortion[1]);
						dist[2] = ScalarCast(e->distortion[2]);
						dist[3] = ScalarCast(e->distortion[3]);
					} else {
						dist[0] = 0; dist[1] = 0; dist[2] = 0; dist[3] = 0;
					}
					distortions_.emplace_back(dist);
				}

				edgeId++;
				nedges2D++;
			}
		}

		// gather each edge members into each vector
		for (const auto e : edgeSet3D)
		{
			const auto vertexP = e->vertexP;
			const auto vertexL = e->vertexL;

			if (!vertexP->fixed && !vertexL->fixed)
				HplBlockPos_.push_back({ vertexP->iP, vertexL->iL, edgeId });

			if (!vertexP->fixed || !vertexL->fixed)
			{
				baseEdges_.push_back(e);
				measurements3D_.emplace_back(e->measurement.data());
				omegas_.push_back(ScalarCast(e->information));
				edge2PL_.push_back({ vertexP->iP, vertexL->iL });
				edge_cameras_.emplace_back(vectorize(e->hasCamera ? e->camera : vertexP->camera));
				uint8_t flag = makeEdgeFlag(vertexP->fixed, vertexL->fixed);

				// Per-edge extrinsics: prefer vertexE if present, else fall back to q_ext/t_ext.
				if (e->vertexE != nullptr)
				{
					q_exts_.emplace_back(e->vertexE->q.coeffs().data());
					t_exts_.emplace_back(e->vertexE->t.data());
				}
				else if (e->hasExtrinsics)
				{
					q_exts_.emplace_back(e->q_ext.coeffs().data());
					t_exts_.emplace_back(e->t_ext.data());
				}
				else
				{
					const double identity_q[4] = { 0.0, 0.0, 0.0, 1.0 };
					const double zero_t[3] = { 0.0, 0.0, 0.0 };
					q_exts_.emplace_back(identity_q);
					t_exts_.emplace_back(zero_t);
				}

				// Joint ext bookkeeping (same as 2D path).
				flag |= EDGE_FLAG_FIXED_E;
					int iPExt = -1;
					int extDedupSlot = -1;
					if (extJoint_ && e->vertexE != nullptr && !e->vertexE->fixed && e->vertexE->iP >= 0)
					{
						iPExt = e->vertexE->iP;
						flag &= static_cast<uint8_t>(~EDGE_FLAG_FIXED_E);
						if (!vertexL->fixed)
						{
							const auto key = std::make_pair(iPExt, vertexL->iL);
							auto [it, inserted] = ext_dedup_map.insert({ key, static_cast<int>(ext_dedup_map.size()) });
							extDedupSlot = it->second;
							if (inserted)
								HplBlockPos_.push_back({ iPExt, vertexL->iL, -1 });
						}
					}
					edgeFlags_.push_back(flag);
					edge2ExtIP_.push_back(iPExt);
					edge2HscPE_.push_back(-1);
					edge_to_ext_dedup_slot_.push_back(extDedupSlot);

				edgeId++;
				nedges3D++;
			}
		}

		// Patch ext HplBlockPos ids and count dedup slots. Body entries reuse the
		// edge-indexed id space [0, nedges); ext entries occupy [nedges, nedges + n_ext_dedup).
		nExtHplBlocks_ = static_cast<int>(ext_dedup_map.size());
		if (nExtHplBlocks_ > 0)
		{
			const int nedges_total = nedges2D + nedges3D;
			std::vector<int> slot_seen(nExtHplBlocks_, 0);
			int patch_cursor = 0;
			for (auto& bp : HplBlockPos_)
			{
				if (bp.id >= 0) continue;  // body entry: already has valid edgeId
				// Find the dedup slot this entry corresponds to by scanning the map.
				// Order of push matches insertion order of ext_dedup_map.
				bp.id = nedges_total + patch_cursor;
				patch_cursor++;
			}
		}

		nedges2D_ = nedges2D;
		nedges3D_ = nedges3D;
		nHplBlocks_ = static_cast<int>(HplBlockPos_.size());

		trace_cuda_ba(
			"solver initialize host graph prepared: active_poses=" + std::to_string(numP_) +
			", active_landmarks=" + std::to_string(numL_) +
			", total_poses=" + std::to_string(verticesP_.size()) +
			", total_landmarks=" + std::to_string(verticesL_.size()) +
			", base_edges=" + std::to_string(baseEdges_.size()) +
			", relative_pose_edges=" + std::to_string(nRelativePoseEdges_) +
			", hpl_blocks=" + std::to_string(nHplBlocks_));

		// set robust kernels
		for (int i = 0; i < EDGE_TYPE_NUM; i++)
			kernels_[i] = kernels[i];

		// create sparse linear solver
		if (!linearSolver_)
			linearSolver_ = SparseLinearSolver::create();

		profItems_.assign(PROF_ITEM_NUM, 0);

		const auto t1 = std::chrono::steady_clock::now();
		trace_cuda_ba("solver initialize end");
		profItems_[PROF_ITEM_INITIALIZE] += get_duration(t0, t1);
	}

	// Resolve direct body / calibration and K / distortion products. A fixed
	// body has no Schur row, but still contributes to the camera normal matrix.
	void buildCameraCrossBlocks(int count)
	{
		const auto outer = Hsc_.outerIndices();
		const auto inner = Hsc_.innerIndices();
		const auto cross = [&](int row, int col) {
			const auto end = inner + outer[row + 1];
			const auto it = std::lower_bound(inner + outer[row], end, col);
			if (it == end || *it != col)
				throw std::logic_error("missing camera Schur cross block");
			return static_cast<int>(it - inner);
		};
		std::vector<int> distortionSlots, hpl;
		if (intrinsicDofs_ == 8)
		{
			distortionSlots.resize(3 * count, -1);
			hpl.resize(d_edge2Hpl_.size());
			d_edge2Hpl_.download(hpl.data());
		}
		for (int e = 0; e < count; ++e)
		{
			const int k = edge2ExtIP_[e];
			if (k < 0) continue;
			const int body = edge2PL_[e].P;
			if (body < numBody_)
				edge2HscPE_[e] = cross(body, k);
			if (intrinsicDofs_ != 8) continue;
			const int slot = distortionHpl_[e];
			if (slot >= 0) distortionSlots[3 * e] = hpl[count + slot];
			if (body < numBody_) distortionSlots[3 * e + 1] = cross(body, k + 1);
			distortionSlots[3 * e + 2] = cross(k, k + 1);
		}
		if (!distortionSlots.empty())
			d_distortionSlots_.assign(distortionSlots.size(), distortionSlots.data());
	}

	void buildStructure()
	{
		trace_cuda_ba(
			"buildStructure begin: poses=" + std::to_string(numP_) +
			", landmarks=" + std::to_string(numL_) +
			", edges2d=" + std::to_string(nedges2D_) +
			", edges3d=" + std::to_string(nedges3D_));

		const auto t0 = get_time_point();

		// allocate device buffers
		d_x_.resize(numP_ * PDIM + numL_ * LDIM);
		d_b_.resize(numP_ * PDIM + numL_ * LDIM);

		if (optimizeP_)
		{
			d_xp_.map(numP_, d_x_.data());
			d_bp_.map(numP_, d_b_.data());
			d_Hpp_.resize(numP_);
			d_HppBackup_.resize(numP_);
		}

		// Option 4 Phase 2+: deterministic pose-block accumulation. Allocate
		// fixed-point int64 mirror buffers for d_Hpp_ (Phase 2) and d_bp_
		// (Phase 3a) whenever pose vertices are optimized. The kernel routes
		// body-range writes into these buffers on every Local BA run; joint
		// extrinsics, when enabled, reuse the same full-size mirror for the
		// ext-range slots. The historical member names include "_ext_" because
		// the buffers were first introduced for joint extrinsics, but they now
		// cover all pose slots.
		if (deterministicAccum_ && optimizeP_ && numP_ > 0)
		{
			d_Hpp_int_ext_.resize(static_cast<size_t>(d_Hpp_.elemSize()));
			d_bp_int_ext_.resize(static_cast<size_t>(d_bp_.elemSize()));
		}

		if (optimizeL_)
		{
			d_xl_.map(numL_, d_x_.data() + numP_ * PDIM);
			d_bl_.map(numL_, d_b_.data() + numP_ * PDIM);
			d_Hll_.resize(numL_);
			d_HllBackup_.resize(numL_);

			// Phase 3c: allocate fixed-point int64 mirror buffers for d_Hll_ and
			// d_bl_ whenever deterministic accumulation is requested. The gate is
			// independent of extJoint_ because landmark atomic sites accumulate
			// for every edge (not just ext-coupled ones).
			if (deterministicAccum_ && numL_ > 0)
			{
				d_Hll_int_.resize(static_cast<size_t>(d_Hll_.elemSize()));
				d_bl_int_.resize(static_cast<size_t>(d_bl_.elemSize()));
			}
		}

		if (optimizeP_ && optimizeL_)
		{
			// build Hpl block matrix structure
			d_Hpl_.resize(numP_, numL_);
			d_Hpl_.resizeNonZeros(nHplBlocks_);

			d_HplBlockPos_.assign(nHplBlocks_, HplBlockPos_.data());
			d_nnzPerCol_.resize(numL_ + 1);
			// indexPL now holds both body-edge slots [0, nedges) and ext dedup
			// slots [nedges, nedges + nExtHplBlocks_).
			const int nedges_total = static_cast<int>(baseEdges_.size());
			d_edge2Hpl_.resize(nedges_total + nExtHplBlocks_);

			gpu::buildHplStructure(d_HplBlockPos_, d_Hpl_, d_edge2Hpl_, d_nnzPerCol_);

			// build Hschur block matrix structure. Joint mode passes ext vertices
			// so shared landmarks produce body-ext and ext-ext cross blocks.
			Hsc_.resize(numP_, numP_);
			Hsc_.constructFromVerticesAndRelativeEdges(verticesL_, relativePoseEdges_);
			Hsc_.convertBSRToCSR();

				d_Hsc_.resize(numP_, numP_);
				d_Hsc_.resizeNonZeros(Hsc_.nblocks());
				d_Hsc_.upload(nullptr, Hsc_.outerIndices(), Hsc_.innerIndices());
				d_HscDirect_.resize(numP_, numP_);
				d_HscDirect_.resizeNonZeros(Hsc_.nblocks());
				d_HscDirect_.upload(nullptr, Hsc_.outerIndices(), Hsc_.innerIndices());

				// Phase 3d: allocate fixed-point int64 mirror for d_HscDirect_
				// when deterministic accumulation is active on the joint ext
				// path. The HscDirect structure is only populated inside this
				// `optimizeP_ && optimizeL_` block and only receives atomic
				// writes (no ASSIGN), so sizing from `d_HscDirect_.nnz()` is
				// safe here (after resizeNonZeros above).
				if (deterministicAccum_ && extJoint_ && numExt_ > 0 && d_HscDirect_.nnz() > 0)
				{
					const size_t nHsc = static_cast<size_t>(d_HscDirect_.nnz()) *
						static_cast<size_t>(PDIM) * static_cast<size_t>(PDIM);
					d_HscDirect_int_.resize(nHsc);
				}

				// Phase 3e: allocate fixed-point int64 mirror for d_Hpl_ when
				// deterministic accumulation is active and the joint ext path
				// has atomic-accumulated Hpl slots. The mirror shares the full
				// `Hpl.values()` layout (nnz * PDIM * LDIM), but only the
				// `nExtHplBlocks_` ext dedup slots are written — body slots
				// use ASSIGN in the double buffer and are never touched via
				// this int64 pointer. Sized from `d_Hpl_.nnz()` which was
				// established by `resizeNonZeros(nHplBlocks_)` above.
				if (deterministicAccum_ && extJoint_ && nExtHplBlocks_ > 0 && d_Hpl_.nnz() > 0)
				{
					const size_t nHpl = static_cast<size_t>(d_Hpl_.nnz()) *
						static_cast<size_t>(PDIM) * static_cast<size_t>(LDIM);
					d_Hpl_ext_int_.resize(nHpl);
				}

				// Phase 3f: allocate fixed-point int64 mirrors for the Schur
				// complement DEACCUM_ATOMIC sites (bsc in computeBschureKernel
				// and Hsc in computeHschureKernel). These run on every LM
				// iteration inside `solve()` so the gate is independent of
				// extJoint_ — both body-only and joint-ext paths benefit from
				// deterministic accumulation here. Sized from numP_ / d_Hsc_.
				if (deterministicAccum_ && numP_ > 0)
				{
					d_bsc_int_.resize(static_cast<size_t>(numP_) *
						static_cast<size_t>(PDIM));
				}
				if (deterministicAccum_ && d_Hsc_.nnz() > 0)
				{
					const size_t nHsc = static_cast<size_t>(d_Hsc_.nnz()) *
						static_cast<size_t>(PDIM) * static_cast<size_t>(PDIM);
					d_Hsc_int_.resize(nHsc);
				}

			d_HscCSR_.resize(Hsc_.nnzSymm());
			d_BSR2CSR_.assign(Hsc_.nnzSymm(), (int*)Hsc_.BSR2CSR());

			const int hplPairCapacity = hplPairEnumerationUpperBound();
			trace_cuda_ba(
				"Hschur multiply slots: hsc_unique_pairs=" + std::to_string(Hsc_.nmulBlocks()) +
				", hpl_pair_capacity=" + std::to_string(hplPairCapacity) +
				", hpl_blocks=" + std::to_string(nHplBlocks_));
			d_HscMulBlockIds_.resize(hplPairCapacity);
			gpu::findHschureMulBlockIndices(d_Hpl_, d_Hsc_, d_HscMulBlockIds_);

			d_bsc_.resize(numP_);
			d_invHll_.resize(numL_);
			d_Hpl_invHll_.resize(nHplBlocks_);

			d_edge2Hpl2D_.map(nedges2D_, d_edge2Hpl_.data());
			d_edge2Hpl3D_.map(nedges3D_, d_edge2Hpl_.data() + nedges2D_);

			// Joint-mode: compose d_edge2HplExt_ per edge by indexing
			// d_edge2Hpl_[nedges_total + slot_id]. We resize a dedicated array even
			// when nExt=0 so downstream kernel call signatures stay uniform.
			d_edge2HplExt_.resize(nedges_total);
			if (extJoint_ && nExtHplBlocks_ > 0)
			{
				gpu::buildEdgeExtHpl(edge_to_ext_dedup_slot_.data(),
					nedges_total, nExtHplBlocks_, d_edge2Hpl_, d_edge2HplExt_);
			}
			else
			{
				gpu::fillEdge2HplExtSentinel(d_edge2HplExt_, nedges_total);
			}
			d_edge2HplExt2D_.map(nedges2D_, d_edge2HplExt_.data());
			d_edge2HplExt3D_.map(nedges3D_, d_edge2HplExt_.data() + nedges2D_);

			// Upload per-edge ext iP (needed by kernel to atomic-add into Hpp[iP_ext] / bp[iP_ext]).
				if (!edge2ExtIP_.empty())
				{
					d_edge2ExtIP_.assign(static_cast<size_t>(nedges_total), edge2ExtIP_.data());
				}
				else
			{
				d_edge2ExtIP_.resize(nedges_total);
				gpu::fillEdge2HplExtSentinel(d_edge2ExtIP_, nedges_total);
				}
				d_edge2ExtIP2D_.map(nedges2D_, d_edge2ExtIP_.data());
				d_edge2ExtIP3D_.map(nedges3D_, d_edge2ExtIP_.data() + nedges2D_);

				// Build per-edge direct Hsc(body, ext) block slot. Joint mode appends ext
				// vertices after active body pose vertices, so body/ext cross terms always
				// live in the upper-triangular Hsc structure at row=min(iP, iPExt), col=max(...).
				edge2HscPE_.assign(static_cast<size_t>(nedges_total), -1);
				if (extJoint_ && numExt_ > 0)
					buildCameraCrossBlocks(nedges_total);
				d_edge2HscPE_.assign(static_cast<size_t>(nedges_total), edge2HscPE_.data());
				d_edge2HscPE2D_.map(nedges2D_, d_edge2HscPE_.data());
				d_edge2HscPE3D_.map(nedges3D_, d_edge2HscPE_.data() + nedges2D_);

				if (nRelativePoseEdges_ > 0)
				{
					const int* hscOuter = Hsc_.outerIndices();
					const int* hscInner = Hsc_.innerIndices();
					for (int edge_idx = 0; edge_idx < nRelativePoseEdges_; ++edge_idx)
					{
						const int fromActive = relativePoseEdge2P_[edge_idx][2];
						const int toActive = relativePoseEdge2P_[edge_idx][3];
						if (fromActive < 0 || toActive < 0 || fromActive == toActive)
							continue;

						const int row = std::min(fromActive, toActive);
						const int col = std::max(fromActive, toActive);
						for (int hidx = hscOuter[row]; hidx < hscOuter[row + 1]; ++hidx)
						{
							if (hscInner[hidx] == col)
							{
								relativePoseEdge2Hsc_[edge_idx] = hidx;
								break;
							}
						}
					}
				}
			}

		// upload solutions to device memory
		// Include joint-mode ext vertices: qs_/ts_ hold all slots (body active + ext + body fixed).
		d_solution_.resize(qs_.size() * 7 + Xws_.size() * 3);
		d_solutionBackup_.resize(d_solution_.size());

		d_qs_.map(qs_.size(), d_solution_.data());
		d_ts_.map(ts_.size(), d_qs_.data() + d_qs_.size());
		d_Xws_.map(Xws_.size(), d_ts_.data() + d_ts_.size());

		d_qs_.upload(qs_.data());
		d_ts_.upload(ts_.data());
		if (constraints_.masks.size())
			constraints_.prepare(d_qs_, d_ts_, true);
		d_Xws_.upload(Xws_.data());

		// upload edge information to device memory
		d_measurements2D_.assign(nedges2D_, measurements2D_.data());
		d_measurements3D_.assign(nedges3D_, measurements3D_.data());
		d_errors2D_.resize(nedges2D_);
		d_errors3D_.resize(nedges3D_);
		d_omegas2D_.assign(nedges2D_, omegas_.data());
		d_omegas3D_.assign(nedges3D_, omegas_.data() + nedges2D_);
		d_Xcs2D_.resize(nedges2D_);
		d_Xcs3D_.resize(nedges3D_);
		d_edge2PL2D_.assign(nedges2D_, edge2PL_.data());
		d_edge2PL3D_.assign(nedges3D_, edge2PL_.data() + nedges2D_);
		d_edgeFlags2D_.assign(nedges2D_, edgeFlags_.data());
		d_edgeFlags3D_.assign(nedges3D_, edgeFlags_.data() + nedges2D_);

		// upload per-edge extrinsics to device memory
		d_q_exts_2D_.assign(nedges2D_, q_exts_.data());
		d_q_exts_3D_.assign(nedges3D_, q_exts_.data() + nedges2D_);
		d_t_exts_2D_.assign(nedges2D_, t_exts_.data());
		d_t_exts_3D_.assign(nedges3D_, t_exts_.data() + nedges2D_);

		// upload per-edge distortion coefficients to device memory (2D only)
		d_distortions_2D_.assign(nedges2D_, distortions_.data());

		// upload per-edge camera intrinsics to device memory
		d_edge_cameras_2D_.assign(nedges2D_, edge_cameras_.data());
		if (intrinsicDofs_)
		{
			d_originalCameras_.assign(nedges2D_, edge_cameras_.data());
			d_originalDistortions_.assign(nedges2D_, distortions_.data());
		}
		d_edge_cameras_3D_.assign(nedges3D_, edge_cameras_.data() + nedges2D_);
		d_relativePoseEdge2P_.assign(nRelativePoseEdges_, relativePoseEdge2P_.data());
		d_relativePoseInfos_.assign(nRelativePoseEdges_, relativePoseInfos_.data());
		d_relativePoseMasks_.assign(nRelativePoseEdges_, relativePoseMasks_.data());
		d_relativePoseRobustKernelTypes_.assign(
			nRelativePoseEdges_, relativePoseRobustKernelTypes_.data());
		d_relativePoseRobustConfigs_.assign(
			nRelativePoseEdges_, relativePoseRobustConfigs_.data());
		d_relativePoseMeasuredQs_.assign(nRelativePoseEdges_, relativePoseMeasuredQs_.data());
		d_relativePoseMeasuredTs_.assign(nRelativePoseEdges_, relativePoseMeasuredTs_.data());
		d_relativePoseErrors_.resize(nRelativePoseEdges_);
		d_relativePoseEdge2Hsc_.assign(nRelativePoseEdges_, relativePoseEdge2Hsc_.data());

		d_chi_.resize(1);
		// Option 4 Phase 3g: single-element int64 accumulator shared between
		// computeErrors and computeScale. Same allocation gate as the other
		// Phase 3 mirrors: only needed when the deterministic path is enabled.
		if (deterministicAccum_)
			d_chi_int_.resize(1);

		d_chiSqs_.resize(baseEdges_.size());
		d_chiSqs2D_.map(nedges2D_, d_chiSqs_.data());
		d_chiSqs3D_.map(nedges3D_, d_chiSqs_.data() + nedges2D_);

		// upload camera parameters to device memory
		d_cameras_.assign(cameras_.size(), cameras_.data());

		const auto t1 = get_time_point();

		// analyze pattern of Hschur matrix (symbolic decomposition)
		if (optimizeP_ && optimizeL_)
		{
			trace_cuda_ba("buildStructure symbolic initialize begin");
			linearSolver_->initialize(Hsc_);
			trace_cuda_ba("buildStructure symbolic initialize end");
		}

		const auto t2 = get_time_point();

		profItems_[PROF_ITEM_BUILD_STRUCTURE] += get_duration(t0, t1);
		profItems_[PROF_ITEM_DECOMP_SYMBOLIC] += get_duration(t1, t2);
	}

	double computeErrors(double* visualChi2 = nullptr, double* relativePoseChi2 = nullptr)
	{
		const auto t0 = get_time_point();

		// Joint mode: refresh per-edge q_exts/t_exts from the (potentially updated)
		// qs_/ts_ slots so the projection kernel sees the current ext state.
		syncExtSolutionToPerEdge();

		// Option 4 Phase 3g: route the final chi2 reduction through the
		// deterministic int64 accumulator when the flag is active. The 2D and
		// 3D paths reuse the same single-element buffer; they run sequentially
		// so no interference. Passing nullptr preserves the legacy double path.
		long long* chi_int_ptr = deterministicAccum_ && d_chi_int_.size() > 0
			? d_chi_int_.data() : nullptr;

		const Scalar chi2D = gpu::computeActiveErrors(d_qs_, d_ts_, d_cameras_, d_Xws_, d_measurements2D_,
			d_omegas2D_, d_edge2PL2D_, d_q_exts_2D_, d_t_exts_2D_, d_distortions_2D_, d_edge_cameras_2D_, kernels_[0], d_errors2D_, d_Xcs2D_, d_chi_, chi_int_ptr);

		const Scalar chi3D = gpu::computeActiveErrors(d_qs_, d_ts_, d_cameras_, d_Xws_, d_measurements3D_,
			d_omegas3D_, d_edge2PL3D_, d_q_exts_3D_, d_t_exts_3D_, d_edge_cameras_3D_, kernels_[1], d_errors3D_, d_Xcs3D_, d_chi_, chi_int_ptr);
		const Scalar chiRelativePose = gpu::computeRelativePosePriorErrors(d_qs_, d_ts_,
			d_relativePoseEdge2P_, d_relativePoseMeasuredQs_, d_relativePoseMeasuredTs_,
			d_relativePoseInfos_, d_relativePoseMasks_, d_relativePoseRobustKernelTypes_,
			d_relativePoseRobustConfigs_, d_relativePoseErrors_, d_chi_, chi_int_ptr);

		const auto t1 = get_time_point();
		profItems_[PROF_ITEM_COMPUTE_ERROR] += get_duration(t0, t1);
		if (visualChi2 != nullptr)
			*visualChi2 = static_cast<double>(chi2D + chi3D);
		if (relativePoseChi2 != nullptr)
			*relativePoseChi2 = static_cast<double>(chiRelativePose);

		return chi2D + chi3D + chiRelativePose;
	}

	// Joint mode: scatter the current ext solution (qs_/ts_ at iP in [numBody_, numBody_+numExt_))
	// into the per-edge q_exts_/t_exts_ arrays that the error/Jacobian kernels read.
	// No-op when joint mode is OFF (d_edge2ExtIP_ is all -1) and when numExt_==0.
	void syncExtSolutionToPerEdge()
	{
		if (!extJoint_ || numExt_ == 0)
			return;
		if (intrinsicDofs_)
		{
			gpu::syncIntrinsicsToPerEdge(d_qs_, d_edge2ExtIP2D_, d_originalCameras_,
				d_originalDistortions_, d_edge_cameras_2D_, d_distortions_2D_, intrinsicDofs_, nedges2D_);
			return;
		}
		gpu::syncExtSolutionToPerEdge(d_qs_, d_ts_, d_edge2ExtIP2D_, d_q_exts_2D_, d_t_exts_2D_, nedges2D_);
		gpu::syncExtSolutionToPerEdge(d_qs_, d_ts_, d_edge2ExtIP3D_, d_q_exts_3D_, d_t_exts_3D_, nedges3D_);
	}

	void buildSystem()
	{
		const auto t0 = get_time_point();

		////////////////////////////////////////////////////////////////////////////////////
		// Build linear system about solution increments Δx
		// H*Δx = -b
		// 
		// coefficient matrix are divided into blocks, and each block is calculated
		// | Hpp  Hpl ||Δxp| = |-bp|
		// | HplT Hll ||Δxl|   |-bl|
		////////////////////////////////////////////////////////////////////////////////////

			// Joint mode: ext Hpl slots use ACCUM_ATOMIC (multiple edges may share a dedup slot).
			// We zero the entire Hpl nnz region so ext slots start at 0; body slots are safely
			// overwritten by ASSIGN on every edge so the zero has no effect on them.
			if (extJoint_ && nExtHplBlocks_ > 0)
				d_Hpl_.fillZero();
			d_HscDirect_.fillZero();

			// Option 4 Phase 2+: deterministic Hpp[iP] (Phase 2) and bp[iP]
			// (Phase 3a) accumulation for every optimized pose slot. This must
			// not be gated by extJoint_: body-only Local BA otherwise falls back
			// to atomicAdd(double*) and can produce run-to-run different LM
			// steps. Joint ext slots share the same full-size mirror when they
			// are present.
			const bool useDetAccumP = deterministicAccum_ && optimizeP_ && numP_ > 0
				&& d_Hpp_int_ext_.size() > 0 && d_bp_int_ext_.size() > 0;
			long long* d_Hpp_int_ext_ptr = nullptr;
			long long* d_bp_int_ext_ptr = nullptr;
			if (useDetAccumP)
			{
				d_Hpp_int_ext_.fillZero();
				d_bp_int_ext_.fillZero();
				d_Hpp_int_ext_ptr = d_Hpp_int_ext_.data();
				d_bp_int_ext_ptr = d_bp_int_ext_.data();
			}
			else
			{
				// 固定小数点経路では変換カーネルが出力全体を上書きする。
				d_Hpp_.fillZero();
				d_bp_.fillZero();
			}

			// Phase 3c: deterministic Hll[iL] + bl[iL] accumulation. Gated by
			// deterministicAccum_ && optimizeL_ && numL_>0 — this is independent
			// of extJoint_ because every edge accumulates into landmark slots.
			// Zero the int64 mirrors, forward the raw pointers to the kernels,
			// and after both 2D/3D calls convert the [0, numL) range back into
			// d_Hll_ / d_bl_. When the flag is off the legacy atomicAdd(double)
			// path is used and this block is a no-op.
			const bool useDetAccumL = deterministicAccum_ && optimizeL_ && numL_ > 0;
			long long* d_Hll_int_ptr = nullptr;
			long long* d_bl_int_ptr = nullptr;
			if (useDetAccumL)
			{
				d_Hll_int_.fillZero();
				d_bl_int_.fillZero();
				d_Hll_int_ptr = d_Hll_int_.data();
				d_bl_int_ptr = d_bl_int_.data();
			}
			else
			{
				// 固定小数点経路では変換カーネルが出力全体を上書きする。
				d_Hll_.fillZero();
				d_bl_.fillZero();
			}

			// Phase 3d: deterministic HscDirect[hscPESlot] accumulation. This
			// remains ext-joint specific because HscDirect is only populated
			// when joint extrinsics optimization is active.
			const bool useDetAccumHsc = deterministicAccum_ && extJoint_ && numExt_ > 0
				&& d_HscDirect_.nnz() > 0 && d_HscDirect_int_.size() > 0;
			long long* d_HscDirect_int_ptr = nullptr;
			if (useDetAccumHsc)
			{
				d_HscDirect_int_.fillZero();
				d_HscDirect_int_ptr = d_HscDirect_int_.data();
			}

			// Phase 3e: deterministic Hpl[hplExtSlot] accumulation for the ext
			// dedup slots of the cross-block Hpl. Gated by
			// deterministicAccum_ && extJoint_ && nExtHplBlocks_>0 so body-only
			// or decoupled runs continue to use the legacy atomic path. Body
			// Hpl slots remain on the ASSIGN path in the double buffer and are
			// not touched via the int64 mirror.
			const bool useDetAccumHpl = deterministicAccum_ && extJoint_
				&& nExtHplBlocks_ > 0 && d_Hpl_.nnz() > 0
				&& d_Hpl_ext_int_.size() > 0;
			long long* d_Hpl_ext_int_ptr = nullptr;
			if (useDetAccumHpl)
			{
				d_Hpl_ext_int_.fillZero();
				d_Hpl_ext_int_ptr = d_Hpl_ext_int_.data();
			}

			gpu::constructQuadraticForm(d_Xcs2D_, d_qs_, d_cameras_, d_errors2D_, d_omegas2D_, d_edge2PL2D_,
				d_edge2Hpl2D_, d_edge2HplExt2D_, d_edge2ExtIP2D_, d_edge2HscPE2D_, d_edgeFlags2D_, d_q_exts_2D_, d_t_exts_2D_, d_distortions_2D_, d_edge_cameras_2D_, kernels_[0], d_Hpp_, d_bp_, d_Hll_, d_bl_, d_Hpl_, d_HscDirect_, d_Hpp_int_ext_ptr, d_bp_int_ext_ptr, d_Hll_int_ptr, d_bl_int_ptr, d_HscDirect_int_ptr, d_Hpl_ext_int_ptr,
				intrinsicDofs_, intrinsicDofs_ == 8 ? d_distortionSlots_.data() : nullptr);

			gpu::constructQuadraticForm(d_Xcs3D_, d_qs_, d_cameras_, d_errors3D_, d_omegas3D_, d_edge2PL3D_,
				d_edge2Hpl3D_, d_edge2HplExt3D_, d_edge2ExtIP3D_, d_edge2HscPE3D_, d_edgeFlags3D_, d_q_exts_3D_, d_t_exts_3D_, d_edge_cameras_3D_, kernels_[1], d_Hpp_, d_bp_, d_Hll_, d_bl_, d_Hpl_, d_HscDirect_, d_Hpp_int_ext_ptr, d_bp_int_ext_ptr, d_Hll_int_ptr, d_bl_int_ptr, d_HscDirect_int_ptr, d_Hpl_ext_int_ptr);

			gpu::constructRelativePosePriorQuadraticForm(d_qs_, d_ts_,
				d_relativePoseMeasuredQs_, d_relativePoseMeasuredTs_, d_relativePoseErrors_,
				d_relativePoseEdge2P_, d_relativePoseInfos_, d_relativePoseEdge2Hsc_,
				d_relativePoseMasks_, d_relativePoseRobustKernelTypes_,
				d_relativePoseRobustConfigs_,
				d_Hpp_, d_bp_, d_HscDirect_, d_Hpp_int_ext_ptr, d_bp_int_ext_ptr,
				d_HscDirect_int_ptr);

			if (useDetAccumP)
			{
				gpu::convertFixedPointSystem(d_Hpp_int_ext_ptr, d_Hpp_.values(), d_Hpp_.elemSize(),
					d_bp_int_ext_ptr, d_bp_.values(), d_bp_.elemSize());
			}
			if (useDetAccumL)
			{
				gpu::convertFixedPointSystem(d_Hll_int_ptr, d_Hll_.values(), d_Hll_.elemSize(),
					d_bl_int_ptr, d_bl_.values(), d_bl_.elemSize());
			}
			if (useDetAccumHsc)
			{
				// Phase 3d: propagate the full HscDirect non-zero range back
				// into double. HscDirect has no ASSIGN writes so the entire
				// `[0, nnz * PDIM * PDIM)` range is converted.
				gpu::convertFixedPointHscDirect(d_HscDirect_int_ptr, d_HscDirect_, d_HscDirect_.nnz());
			}
			if (useDetAccumHpl)
			{
				// Phase 3e: propagate only the ext dedup slots back into
				// `d_Hpl_`. `d_edge2Hpl_` layout: first `nedges_total` entries
				// are per-edge body slot positions (written with ASSIGN and
				// already valid); the tail `nExtHplBlocks_` entries are the
				// ext dedup slots' global nnz positions, which is exactly the
				// index mapping the conversion kernel needs.
				const int nedges_total = nedges2D_ + nedges3D_;
				const int* extSlotGlobalIds = d_edge2Hpl_.data() + nedges_total;
				gpu::convertFixedPointHplExtSlots(d_Hpl_ext_int_ptr, d_Hpl_,
					extSlotGlobalIds, nExtHplBlocks_);
			}

		const auto t1 = get_time_point();
		profItems_[PROF_ITEM_BUILD_SYSTEM] += get_duration(t0, t1);
	}

	bool calibrating() const { return intrinsicDofs_ != 0; }
	bool deterministicAccum() const { return deterministicAccum_; }

	void setDeterministicAccum(bool enabled)
	{
		deterministicAccum_ = enabled;
	}

	// Called from optimize() after maxDiagonal() so the prior doesn't skew
	// the LM lambda seed. Runs every LM iteration (after each buildSystem).
	void applyExtPriorIfEnabled()
	{
		if (!intrinsicDofs_ && extJoint_ && numExt_ > 0)
		{
			gpu::addExtPrior(d_Hpp_, numBody_, numExt_,
				ScalarCast(kExtPriorLambdaRot), ScalarCast(kExtPriorLambdaTrans));
		}
	}

	double maxDiagonal()
	{
		DeviceBuffer<Scalar> d_buffer(16);
		const Scalar maxP = gpu::maxDiagonal(d_Hpp_, d_buffer);
		const Scalar maxL = gpu::maxDiagonal(d_Hll_, d_buffer);
		return std::max(maxP, maxL);
	}

	void setLambda(double lambda)
	{
		gpu::addLambda(d_Hpp_, ScalarCast(lambda), d_HppBackup_);
		gpu::addLambda(d_Hll_, ScalarCast(lambda), d_HllBackup_);
	}

	void restoreDiagonal()
	{
		gpu::restoreDiagonal(d_Hpp_, d_HppBackup_);
		gpu::restoreDiagonal(d_Hll_, d_HllBackup_);
	}

	bool solve()
	{
		if (constraints_.masks.size())
			constraints_.prepare(d_qs_, d_ts_, false);
		if (optimizeP_ && optimizeL_)
		{
			trace_cuda_ba("solve begin: schur complement");
			const auto t0 = get_time_point();

			////////////////////////////////////////////////////////////////////////////////////
			// Schur complement
			// bSc = -bp + Hpl*Hll^-1*bl
			// HSc = Hpp - Hpl*Hll^-1*HplT
			////////////////////////////////////////////////////////////////////////////////////
			// Phase 3f: deterministic DEACCUM path for the Schur complement
			// update. Gates run unconditionally when the mirror buffers are
			// allocated (allocation itself is gated on deterministicAccum_
			// in buildStructure). Caller contract: zero `src_int` before the
			// kernel launch, then propagate additively into the double buffer
			// after the kernel completes.
			const bool useDetAccumBsc = deterministicAccum_ && d_bsc_int_.size() > 0;
			const bool useDetAccumHsc = deterministicAccum_ && d_Hsc_int_.size() > 0;
			long long* d_bsc_int_ptr = nullptr;
			long long* d_Hsc_int_ptr = nullptr;
			if (useDetAccumBsc)
			{
				d_bsc_int_.fillZero();
				d_bsc_int_ptr = d_bsc_int_.data();
			}
			if (useDetAccumHsc)
			{
				d_Hsc_int_.fillZero();
				d_Hsc_int_ptr = d_Hsc_int_.data();
			}

			gpu::computeBschure(d_bp_, d_Hpl_, d_Hll_, d_bl_, d_bsc_, d_invHll_, d_Hpl_invHll_,
				d_bsc_int_ptr);
				gpu::computeHschure(d_Hpp_, d_HscDirect_, d_Hpl_invHll_, d_Hpl_, d_HscMulBlockIds_, d_Hsc_,
					d_Hsc_int_ptr);

			if (useDetAccumBsc)
			{
				gpu::convertFixedPointBsc(d_bsc_int_ptr, d_bsc_, numP_);
			}
			if (useDetAccumHsc)
			{
				gpu::convertFixedPointHsc(d_Hsc_int_ptr, d_Hsc_, d_Hsc_.nnz());
			}
			if (constraints_.masks.size())
				constraints_.reduce(d_Hsc_, d_bsc_);
			trace_cuda_ba("solve schur complement end");

			const auto t1 = get_time_point();

			////////////////////////////////////////////////////////////////////////////////////
			// Solve linear equation about Δxp
			// HSc*Δxp = bp
			////////////////////////////////////////////////////////////////////////////////////
			trace_cuda_ba("solve convertHschureBSRToCSR begin");
			gpu::convertHschureBSRToCSR(d_Hsc_, d_BSR2CSR_, d_HscCSR_);
			trace_cuda_ba("solve convertHschureBSRToCSR end");
			trace_cuda_ba("solve linearSolver begin");
			const bool success = linearSolver_->solve(d_HscCSR_, d_bsc_.values(), d_xp_.values());
			trace_cuda_ba(std::string("solve linearSolver end: success=") + (success ? "true" : "false"));
			if (!success)
				return false;

			const auto t2 = get_time_point();

			////////////////////////////////////////////////////////////////////////////////////
			// Solve linear equation about Δxl
			// Hll*Δxl = -bl - HplT*Δxp
			////////////////////////////////////////////////////////////////////////////////////
			trace_cuda_ba("solve schurComplementPost begin");
			if (constraints_.masks.size())
				constraints_.recover(d_xp_);
			gpu::schurComplementPost(d_invHll_, d_bl_, d_Hpl_, d_xp_, d_xl_);
			trace_cuda_ba("solve schurComplementPost end");

			const auto t3 = get_time_point();
			profItems_[PROF_ITEM_SCHUR_COMPLEMENT] += (get_duration(t0, t1) + get_duration(t2, t3));
			profItems_[PROF_ITEM_DECOMP_NUMERICAL] += get_duration(t1, t2);
		}
		// pose only optimization
		else if (optimizeP_)
		{
			if (constraints_.masks.size())
				constraints_.solveDiagonal(d_Hpp_, d_bp_, d_xp_);
			else
				gpu::solveDiagonalSystem(d_Hpp_, d_bp_, d_xp_);
		}
		// landmark only optimization
		else
		{
			gpu::solveDiagonalSystem(d_Hll_, d_bl_, d_xl_);
		}

		return true;
	}

	void update(Scalar minimumDepth)
	{
		const auto t0 = get_time_point();

		if (intrinsicDofs_)
			gpu::updateIntrinsics(d_xp_, d_qs_, d_ts_, numBody_, intrinsicDofs_);
		else if (extJoint_ && numExt_ > 0)
		{
			// Joint mode: body slots update normally; ext slots get per-iteration
			// clamping inside the kernel.
			gpu::updatePoses(d_xp_, d_qs_, d_ts_, numBody_,
				ScalarCast(kExtMaxTranslationPerIter), ScalarCast(kExtMaxRotationPerIter));
		}
		else
		{
			gpu::updatePoses(d_xp_, d_qs_, d_ts_);
		}
		if (constraints_.masks.size())
			constraints_.retract(d_qs_, d_ts_);
		gpu::updateLandmarks(d_xl_, d_Xws_);
		if (minimumDepth > 0 && optimizeP_ && optimizeL_)
		{
			syncExtSolutionToPerEdge();
			gpu::projectMonocularDepth(minimumDepth, d_qs_, d_ts_, d_edge2PL2D_,
				d_q_exts_2D_, d_t_exts_2D_, d_invHll_, d_Xws_, depthPlanes_);
		}

		const auto t1 = get_time_point();
		profItems_[PROF_ITEM_UPDATE] += get_duration(t0, t1);
	}

	double computeScale(double lambda)
	{
		// Option 4 Phase 3g: same int64 accumulator used for chi2 is reused for
		// the LM denominator `x.(lambda*x + b)`. `gpu::computeScale` now returns
		// the scalar directly (unified with `computeActiveErrors`'s signature)
		// so there is no host-side `download` here anymore.
		long long* scale_int_ptr = deterministicAccum_ && d_chi_int_.size() > 0
			? d_chi_int_.data() : nullptr;
		return gpu::computeScale(d_x_, d_b_, d_chi_, ScalarCast(lambda), scale_int_ptr);
	}

	void push()
	{
		d_solution_.copyTo(d_solutionBackup_);
	}

	void pop()
	{
		d_solutionBackup_.copyTo(d_solution_);
	}

	// Body-from-world stores t = -R C. Read both the seed and the trial
	// at solver precision before computing world-space centers in double.
	BodyPose bodyPose(size_t i) const
	{
		Eigen::Quaterniond q;
		Eigen::Vector3d t;
		qs_[i].copyTo(q.coeffs().data());
		ts_[i].copyTo(t.data());
		q.normalize();
		return {q.conjugate() * (-t), q};
	}

	std::vector<BodyPose> bodyPoses() const
	{
		std::vector<BodyPose> poses(numBody_);
		for (size_t i = 0; i < poses.size(); ++i)
			poses[i] = bodyPose(i);
		return poses;
	}

	// The active body slots precede all extrinsics and fixed poses. Reuse the
	// host pose buffers without downloading landmarks or touching user vertices.
	double meanPoseDisplacement(const std::vector<BodyPose>& initial)
	{
		d_qs_.download(qs_.data());
		d_ts_.download(ts_.data());
		double sum = 0;
		size_t moving = 0;
		for (size_t i = 0; i < initial.size(); ++i)
		{
			const auto pose = bodyPose(i);
			const double delta = (pose.center - initial[i].center).norm();
			// A pure rotation is a changed pose with zero translation.
			constexpr double stationaryRadians = 1e-9 * 3.141592653589793 / 180;
			if (delta <= 1e-9 && pose.rotation.angularDistance(initial[i].rotation) <= stationaryRadians)
				continue;
			sum += delta;
			++moving;
		}
		return moving ? sum / moving : 0;
	}

	void finalize()
	{
		d_qs_.download(qs_.data());
		d_ts_.download(ts_.data());
		d_Xws_.download(Xws_.data());

		// Layout: qs_/ts_ = [active_body_poses | ext_joint_slots | fixed_body_poses].
		// verticesP_ only stores body poses (active first, then fixed), so we write
		// back body slots via verticesP_ with an offset that skips the ext slots.
		const size_t nActiveBody = static_cast<size_t>(numBody_);
		const size_t nExt = static_cast<size_t>(numExt_);

		// Active body poses: qs_[0..nActiveBody) ↔ verticesP_[0..nActiveBody).
		for (size_t i = 0; i < nActiveBody && i < verticesP_.size(); i++)
		{
			qs_[i].copyTo(verticesP_[i]->q.coeffs().data());
			ts_[i].copyTo(verticesP_[i]->t.data());
		}

		for (auto camera : verticesEJoint_)
		{
			const int k = camera->iP;
			if (!intrinsicDofs_)
			{
				qs_[k].copyTo(camera->q.coeffs().data());
				ts_[k].copyTo(camera->t.data());
				continue;
			}
			camera->intrinsics = initialIntrinsics_.at(camera);
			gpu::applyIntrinsicCorrection(camera->intrinsics.data(), qs_[k], intrinsicDofs_);
			if (intrinsicDofs_ == 8)
				for (int j = 0; j < 4; ++j)
					camera->intrinsics[4 + j] += 0.001 * qs_[k + 1][j];
		}

		// Fixed body poses (pinned at start): qs_[nActiveBody+nExt..qs_.size())
		// ↔ verticesP_[nActiveBody..verticesP_.size()).
		for (size_t vpi = nActiveBody; vpi < verticesP_.size(); vpi++)
		{
			const size_t qIdx = nExt + vpi;  // shift by ext slot count
			if (qIdx >= qs_.size()) break;
			qs_[qIdx].copyTo(verticesP_[vpi]->q.coeffs().data());
			ts_[qIdx].copyTo(verticesP_[vpi]->t.data());
		}

		for (size_t i = 0; i < verticesL_.size(); i++)
			Xws_[i].copyTo(verticesL_[i]->Xw.data());
	}

	void getChiSqs(std::unordered_map<const BaseEdge*, double>& chiSqs)
	{
		chiSqs.clear();

		chiSqs_.resize(baseEdges_.size());

		// Joint mode: final solution resides in qs_/ts_; refresh q_exts_/t_exts_ so
		// per-edge chi-squared uses the optimized extrinsics.
		syncExtSolutionToPerEdge();

		// compute chi-squares
		gpu::computeChiSquares(d_qs_, d_ts_, d_cameras_, d_Xws_, d_measurements2D_,
			d_omegas2D_, d_edge2PL2D_, d_q_exts_2D_, d_t_exts_2D_, d_distortions_2D_, d_edge_cameras_2D_, d_chiSqs2D_);
		gpu::computeChiSquares(d_qs_, d_ts_, d_cameras_, d_Xws_, d_measurements3D_,
			d_omegas3D_, d_edge2PL3D_, d_q_exts_3D_, d_t_exts_3D_, d_edge_cameras_3D_, d_chiSqs3D_);
		d_chiSqs_.download(chiSqs_.data());

		for (size_t i = 0; i < chiSqs_.size(); i++)
			chiSqs[baseEdges_[i]] = chiSqs_[i];
	}

	void getTimeProfile(TimeProfile& prof) const
	{
		static const char* profileItemString[PROF_ITEM_NUM] =
		{
			"0: Initialize Optimizer",
			"1: Build Structure",
			"2: Compute Error",
			"3: Build System",
			"4: Schur Complement",
			"5: Symbolic Decomposition",
			"6: Numerical Decomposition",
			"7: Update Solution"
		};

		prof.clear();
		for (int i = 0; i < PROF_ITEM_NUM; i++)
			prof[profileItemString[i]] = profItems_[i];
	}

private:

	static inline uint8_t makeEdgeFlag(bool fixedP, bool fixedL)
	{
		uint8_t flag = 0;
		if (fixedP) flag |= EDGE_FLAG_FIXED_P;
		if (fixedL) flag |= EDGE_FLAG_FIXED_L;
		return flag;
	}

	int hplPairEnumerationUpperBound() const
	{
		// Schur multiply index generation enumerates every Hpl row-slot pair per
		// landmark column. This can exceed Hsc_.nmulBlocks(), which counts only
		// unique Schur row pairs after host-side deduplication.
		std::vector<int> entriesPerLandmark(static_cast<size_t>(std::max(numL_, 0)), 0);
		for (const auto& blockPos : HplBlockPos_)
		{
			if (blockPos.col < 0 || blockPos.col >= numL_)
			{
				throw std::runtime_error(
					"invalid Hpl block column: col=" + std::to_string(blockPos.col) +
					", numL=" + std::to_string(numL_));
			}
			entriesPerLandmark[static_cast<size_t>(blockPos.col)]++;
		}

		size_t capacity = 0;
		for (const int count : entriesPerLandmark)
		{
			const size_t n = static_cast<size_t>(count);
			capacity += n * (n + 1U) / 2U;
			if (capacity > static_cast<size_t>(std::numeric_limits<int>::max()))
			{
				throw std::runtime_error("Hpl pair enumeration exceeds int capacity");
			}
		}

		// 同一 (row, col) を指す Hpl slot が複数あると、その pair は Hschur の
		// 対角 block へ解決される。対角 block は convertBSRToCSR が対称化しないので、
		// findHschureMulBlockIndicesKernel は上三角ぶんに加えて転置 pair も発行する。
		// 多重度 m の組ごとに m(m-1)/2 件増えるぶんをここで見込む。見込み忘れると
		// kernel の overflow flag が立つ。
		std::unordered_map<long long, int> slotMultiplicity;
		slotMultiplicity.reserve(HplBlockPos_.size() * 2U);
		for (const auto& blockPos : HplBlockPos_)
		{
			const long long key = (static_cast<long long>(blockPos.row) << 32) |
				static_cast<long long>(static_cast<unsigned int>(blockPos.col));
			slotMultiplicity[key]++;
		}
		for (const auto& entry : slotMultiplicity)
		{
			const size_t m = static_cast<size_t>(entry.second);
			if (m <= 1U)
			{
				continue;
			}
			capacity += m * (m - 1U) / 2U;
			if (capacity > static_cast<size_t>(std::numeric_limits<int>::max()))
			{
				throw std::runtime_error("Hpl pair enumeration exceeds int capacity");
			}
		}
		return static_cast<int>(capacity);
	}

	////////////////////////////////////////////////////////////////////////////////////
	// host buffers
	////////////////////////////////////////////////////////////////////////////////////

	// graph components
	std::vector<VertexP*> verticesP_;
	std::vector<VertexL*> verticesL_;
	std::vector<ExtrinsicsVertex*> verticesEJoint_;  // joint-mode unfixed ext vertices (iP in [numBody_, numBody_+numExt_))
	std::vector<BaseEdge*> baseEdges_;
	int numP_, numL_, nedges2D_, nedges3D_;
	bool optimizeP_, optimizeL_;

	// Joint-mode extrinsics optimization bookkeeping (Option A).
		int numBody_;            //!< number of unfixed body pose vertices (iP in [0, numBody_))
		int numExt_;             //!< number of unfixed ext vertices (iP in [numBody_, numBody_+numExt_))
		int intrinsicDofs_ = 0;
		std::vector<int> distortionHpl_;
		std::map<ExtrinsicsVertex*, std::array<double, 8>> initialIntrinsics_;
		GpuVec1i d_distortionSlots_;
		GpuVec5d d_originalCameras_;
		GpuVec4d d_originalDistortions_;
		bool extJoint_;          //!< TRIORB_OPTIMIZE_EXTRINSICS_JOINT=1 and unfixed ext vertices present
		int nExtHplBlocks_;      //!< number of unique (iP_ext, iL) pairs contributing to Hpl
		std::vector<int> edge2ExtIP_;                  //!< per-edge iP of ext vertex (-1 if absent/fixed)
		std::vector<int> edge2HscPE_;                  //!< per-edge direct Hsc(body, ext) slot (-1 when absent/fixed)
		std::vector<int> edge_to_ext_dedup_slot_;      //!< per-edge dedup slot id (-1 if no ext contribution)

	// Option 4 Phase 2: deterministic atomic accumulation (joint-mode only).
		bool deterministicAccum_ = false;              //!< set via setDeterministicAccum()

	// solution vectors
	std::vector<Vec4d> qs_;
	std::vector<Vec3d> ts_;
	std::vector<Vec3d> Xws_;

	// edge information
	std::vector<Vec2d> measurements2D_;
	std::vector<Vec3d> measurements3D_;
	std::vector<Scalar> omegas_;
	std::vector<PLIndex> edge2PL_;
	std::vector<uint8_t> edgeFlags_;
	std::vector<Scalar> chiSqs_;
	std::vector<RelativePoseEdge*> relativePoseEdges_;
	std::vector<Vec4i> relativePoseEdge2P_;
	std::vector<Vec2d> relativePoseInfos_;
	std::vector<int> relativePoseMasks_;
	std::vector<int> relativePoseRobustKernelTypes_;
	std::vector<Vec2d> relativePoseRobustConfigs_;
	std::vector<Vec4d> relativePoseMeasuredQs_;
	std::vector<Vec3d> relativePoseMeasuredTs_;
	std::vector<int> relativePoseEdge2Hsc_;
	int nRelativePoseEdges_;

	// per-edge extrinsics (camera_from_body transform)
	std::vector<Vec4d> q_exts_;
	std::vector<Vec3d> t_exts_;

	// per-edge distortion coefficients [k1, k2, k3, k4] (2D edges only)
	std::vector<Vec4d> distortions_;

	// per-edge camera intrinsics. Defaults to the connected pose camera when
	// edge.hasCamera is false.
	std::vector<Vec5d> edge_cameras_;

	// block matrices
	HplSparseBlockMatrix Hpl_;
	HschurSparseBlockMatrix Hsc_;
	SparseLinearSolver::Ptr linearSolver_;
	std::vector<HplBlockPos> HplBlockPos_;
	int nHplBlocks_;

	// camera parameters
	std::vector<Vec5d> cameras_;

	// robust kernels
	RobustKernel kernels_[EDGE_TYPE_NUM];

	////////////////////////////////////////////////////////////////////////////////////
	// device buffers
	////////////////////////////////////////////////////////////////////////////////////

	// solution vectors
	GpuVec1d d_solution_, d_solutionBackup_;
	gpu::PoseConstraints constraints_;
	GpuVec4d d_qs_;
	GpuVec3d d_ts_, d_Xws_;

	// edge information
	GpuVec3d d_Xcs2D_, d_Xcs3D_;
	GpuVec1d d_omegas2D_, d_omegas3D_;
	GpuVec2d d_measurements2D_, d_errors2D_;
	GpuVec3d d_measurements3D_, d_errors3D_;
	GpuVec2i d_edge2PL2D_, d_edge2PL3D_;
	GpuVec1b d_edgeFlags2D_, d_edgeFlags3D_;
	GpuVec1i d_edge2Hpl_, d_edge2Hpl2D_, d_edge2Hpl3D_;
	// Joint-mode ext Hpl slot per edge (-1 sentinel when no ext contribution).
		GpuVec1i d_edge2HplExt_, d_edge2HplExt2D_, d_edge2HplExt3D_;
		// Joint-mode ext iP per edge (-1 sentinel when ext is fixed or unused).
		GpuVec1i d_edge2ExtIP_, d_edge2ExtIP2D_, d_edge2ExtIP3D_;
		// Joint-mode direct Hsc(body, ext) slot per edge (-1 sentinel when absent/fixed).
		GpuVec1i d_edge2HscPE_, d_edge2HscPE2D_, d_edge2HscPE3D_;
		GpuVec1d d_chiSqs_, d_chiSqs2D_, d_chiSqs3D_;
		GpuVec4i d_relativePoseEdge2P_;
		GpuVec2d d_relativePoseInfos_;
		GpuVec1i d_relativePoseMasks_;
		GpuVec1i d_relativePoseRobustKernelTypes_;
		GpuVec2d d_relativePoseRobustConfigs_;
		GpuVec4d d_relativePoseMeasuredQs_;
		GpuVec3d d_relativePoseMeasuredTs_;
		GpuVec6d d_relativePoseErrors_;
		GpuVec1i d_relativePoseEdge2Hsc_;

	// per-edge extrinsics on device
	GpuVec4d d_q_exts_2D_, d_q_exts_3D_;
	GpuVec3d d_t_exts_2D_, d_t_exts_3D_;

	// per-edge distortion on device (2D only)
	GpuVec4d d_distortions_2D_;

	// per-edge camera intrinsics on device
	GpuVec5d d_edge_cameras_2D_, d_edge_cameras_3D_;

	// solution increments Δx = [Δxp Δxl]
	GpuVec1d d_x_;
	GpuPx1BlockVec d_xp_;
	GpuLx1BlockVec d_xl_;

	// coefficient matrix of linear system
	// | Hpp  Hpl ||Δxp| = |-bp|
	// | HplT Hll ||Δxl|   |-bl|
	GpuPxPBlockVec d_Hpp_;
	// Option 4 Phase 2: fixed-point int64 mirror of d_Hpp_.values() used for
	// deterministic atomicAdd on all optimized pose slots. The historical
	// "_ext_" name is retained because the buffer originally covered only the
	// joint-ext range. Allocated when deterministicAccum_ && optimizeP_ &&
	// numP_>0. Size == d_Hpp_.elemSize().
	DeviceBuffer<long long> d_Hpp_int_ext_;
	GpuLxLBlockVec d_Hll_;
	// Option 4 Phase 3c: fixed-point int64 mirror of d_Hll_.values() used for
	// deterministic atomicAdd on the landmark Hessian blocks. Allocated only
	// when deterministicAccum_ && optimizeL_ && numL_>0. Size ==
	// d_Hll_.elemSize() (numL_ * LDIM * LDIM).
	DeviceBuffer<long long> d_Hll_int_;
	GpuHplBlockMat d_Hpl_;
	// Option 4 Phase 3e: fixed-point int64 mirror of d_Hpl_.values() used for
	// deterministic atomicAdd on the ext-range slots of the cross-block Hpl
	// (`hplExtSlot` writes in `constructQuadraticFormKernel`). Allocated only
	// when deterministicAccum_ && extJoint_ && nExtHplBlocks_>0 &&
	// d_Hpl_.nnz()>0. Size == d_Hpl_.nnz() * PDIM * LDIM. Body Hpl slots
	// share the same buffer layout but remain untouched by the int64 path
	// (they use ASSIGN in the double buffer).
	DeviceBuffer<long long> d_Hpl_ext_int_;
	GpuVec3i d_HplBlockPos_;
	GpuVec1d d_b_;
	GpuPx1BlockVec d_bp_;
	// Option 4 Phase 3a: fixed-point int64 mirror of d_bp_.values() used for
	// deterministic atomicAdd on all optimized pose gradient slots. The
	// historical "_ext_" name is retained because the buffer originally
	// covered only the joint-ext range. Allocated when deterministicAccum_ &&
	// optimizeP_ && numP_>0. Size == d_bp_.elemSize().
	DeviceBuffer<long long> d_bp_int_ext_;
	GpuLx1BlockVec d_bl_;
	// Option 4 Phase 3c: fixed-point int64 mirror of d_bl_.values() used for
	// deterministic atomicAdd on the landmark gradient vector. Allocated only
	// when deterministicAccum_ && optimizeL_ && numL_>0. Size ==
	// d_bl_.elemSize() (numL_ * LDIM).
	DeviceBuffer<long long> d_bl_int_;
	GpuPx1BlockVec d_HppBackup_;
	GpuLx1BlockVec d_HllBackup_;

	// schur complement of the H matrix
	// HSc = Hpp - Hpl*inv(Hll)*HplT
	// bSc = -bp + Hpl*inv(Hll)*bl
		GpuHscBlockMat d_Hsc_;
		GpuHscBlockMat d_HscDirect_;
		// Option 4 Phase 3d: fixed-point int64 mirror of d_HscDirect_.values()
		// used for deterministic atomicAdd on the direct body×ext Schur cross
		// block. Allocated only when deterministicAccum_ && extJoint_ &&
		// numExt_>0 && d_HscDirect_.nnz()>0. Size ==
		// d_HscDirect_.nnz() * PDIM * PDIM.
		DeviceBuffer<long long> d_HscDirect_int_;
		// Option 4 Phase 3f: fixed-point int64 mirror of d_Hsc_.values() used
		// for deterministic DEACCUM_ATOMIC inside `computeHschureKernel`
		// (Schur-complement update `Hsc -= Hpl*invHll*HplT`). Allocated only
		// when deterministicAccum_ && d_Hsc_.nnz()>0. Unlike Phase 3d this is
		// active on both body-only and joint-ext paths (the Schur update runs
		// unconditionally during `solve()`). Size == d_Hsc_.nnz() * PDIM * PDIM.
		DeviceBuffer<long long> d_Hsc_int_;
		GpuPx1BlockVec d_bsc_;
		// Option 4 Phase 3f: fixed-point int64 mirror of d_bsc_.values() used
		// for deterministic DEACCUM_ATOMIC inside `computeBschureKernel`
		// (Schur RHS update `bsc -= Hpl*invHll*bl`). Allocated only when
		// deterministicAccum_ && numP_>0, independent of ext-joint path.
		// Size == numP_ * PDIM.
		DeviceBuffer<long long> d_bsc_int_;
	GpuLxLBlockVec d_invHll_;
	GpuVec<unsigned long long> depthPlanes_;
	GpuPxLBlockVec d_Hpl_invHll_;
	GpuVec3i d_HscMulBlockIds_;

	// conversion matrix storage format BSR to CSR
	GpuVec1d d_HscCSR_;
	GpuVec1i d_BSR2CSR_;

	// camera parameters
	GpuVec5d d_cameras_;

	// temporary buffer
	DeviceBuffer<Scalar> d_chi_;
	// Option 4 Phase 3g: single-element int64 mirror of `d_chi_` used for the
	// deterministic final reduction in `computeActiveErrorsKernel` and
	// `computeScaleKernel`. Shared between the two call sites because they
	// never overlap in time (computeErrors runs before computeScale each LM
	// iteration). Allocated only when `deterministicAccum_` is active.
	DeviceBuffer<long long> d_chi_int_;
	GpuVec1i d_nnzPerCol_;

	////////////////////////////////////////////////////////////////////////////////////
	// statistics
	////////////////////////////////////////////////////////////////////////////////////

	std::vector<double> profItems_;
};

/** @brief Implementation of CudaBundleAdjustment.
*/
class CudaBundleAdjustmentImpl : public CudaBundleAdjustment
{
public:

	void addPoseVertex(VertexP* v) override
	{
		vertexMapP_.insert({ v->id, v });
	}

	void addLandmarkVertex(VertexL* v) override
	{
		vertexMapL_.insert({ v->id, v });
	}

	void addExtrinsicsVertex(ExtrinsicsVertex* v) override
	{
		vertexMapE_.insert({ v->id, v });
	}

	void addMonocularEdge(Edge2D* e) override
	{
		if (edgeSet2D_.insert(e).second)
			edges2D_.push_back(e);

		e->vertexP->edges.insert(e);
		e->vertexL->edges.insert(e);
		if (e->vertexE != nullptr) {
			e->vertexE->edges.insert(e);
		}
	}

	void addStereoEdge(Edge3D* e) override
	{
		if (edgeSet3D_.insert(e).second)
			edges3D_.push_back(e);

		e->vertexP->edges.insert(e);
		e->vertexL->edges.insert(e);
		if (e->vertexE != nullptr) {
			e->vertexE->edges.insert(e);
		}
	}

	void addRelativePoseEdge(RelativePoseEdge* e) override
	{
		if (e == nullptr || e->fromVertex == nullptr || e->toVertex == nullptr)
			return;
		if (relativePoseEdgeSet_.insert(e).second)
			relativePoseEdges_.push_back(e);

		e->fromVertex->relativePoseEdges.insert(e);
		e->toVertex->relativePoseEdges.insert(e);
	}

	VertexP* poseVertex(int id) const override
	{
		return vertexMapP_.at(id);
	}

	VertexL* landmarkVertex(int id) const override
	{
		return vertexMapL_.at(id);
	}

	ExtrinsicsVertex* extrinsicsVertex(int id) const override
	{
		auto it = vertexMapE_.find(id);
		return it == vertexMapE_.end() ? nullptr : it->second;
	}

	void removePoseVertex(PoseVertex* v) override
	{
		auto it = vertexMapP_.find(v->id);
		if (it == std::end(vertexMapP_))
			return;

		for (auto e : it->second->edges)
			removeEdge(e);
		for (auto e : it->second->relativePoseEdges)
			removeRelativePoseEdge(e);

		vertexMapP_.erase(it);
	}

	void removeLandmarkVertex(LandmarkVertex* v) override
	{
		auto it = vertexMapL_.find(v->id);
		if (it == std::end(vertexMapL_))
			return;

		for (auto e : it->second->edges)
			removeEdge(e);

		vertexMapL_.erase(it);
	}

	void removeEdge(BaseEdge* e) override
	{
		auto vertexP = e->poseVertex();
		if (vertexP->edges.count(e))
			vertexP->edges.erase(e);

		auto vertexL = e->landmarkVertex();
		if (vertexL->edges.count(e))
			vertexL->edges.erase(e);

		if (auto vertexE = e->extrinsicsVertex()) {
			if (vertexE->edges.count(e))
				vertexE->edges.erase(e);
		}

		if (e->dim() == 2)
		{
			auto edge2D = reinterpret_cast<Edge2D*>(e);
			if (edgeSet2D_.erase(edge2D) > 0)
			{
				auto edge2DIt = std::find(edges2D_.begin(), edges2D_.end(), edge2D);
				if (edge2DIt != edges2D_.end())
					edges2D_.erase(edge2DIt);
			}
		}

		if (e->dim() == 3)
		{
			auto edge3D = reinterpret_cast<Edge3D*>(e);
			if (edgeSet3D_.erase(edge3D) > 0)
			{
				auto edge3DIt = std::find(edges3D_.begin(), edges3D_.end(), edge3D);
				if (edge3DIt != edges3D_.end())
					edges3D_.erase(edge3DIt);
			}
		}
	}

	void removeRelativePoseEdge(RelativePoseEdge* e)
	{
		if (e == nullptr)
			return;
		if (e->fromVertex != nullptr && e->fromVertex->relativePoseEdges.count(e))
			e->fromVertex->relativePoseEdges.erase(e);
		if (e->toVertex != nullptr && e->toVertex->relativePoseEdges.count(e))
			e->toVertex->relativePoseEdges.erase(e);
		if (relativePoseEdgeSet_.erase(e) > 0)
		{
			auto edgeIt = std::find(relativePoseEdges_.begin(), relativePoseEdges_.end(), e);
			if (edgeIt != relativePoseEdges_.end())
				relativePoseEdges_.erase(edgeIt);
		}
	}

	size_t nposes() const override
	{
		return vertexMapP_.size();
	}

	size_t nlandmarks() const override
	{
		return vertexMapL_.size();
	}

	size_t nedges() const override
	{
		return edges2D_.size() + edges3D_.size() + relativePoseEdges_.size();
	}

	void setRobustKernels(RobustKernelType kernelType, double delta, EdgeType edgeType)
	{
		kernels_[IntCast(edgeType)] = RobustKernel(IntCast(kernelType), delta);
	}

	void setMinimumMonocularDepth(double depth) override
	{
		if (!std::isfinite(depth) || depth < 0 || depth > std::numeric_limits<Scalar>::max())
			throw std::invalid_argument("Invalid minimum monocular depth");
		minimumMonocularDepth_ = static_cast<Scalar>(depth);
	}

	void setMaxMeanPoseDisplacement(double metres) override
	{
		if (!std::isfinite(metres) || metres < 0)
			throw std::invalid_argument("Invalid maximum mean pose displacement");
		maxMeanPoseDisplacement_ = metres;
	}

	void setDeterministicAccum(bool enabled) override
	{
		solver_.setDeterministicAccum(enabled);
	}

	void initialize() override
	{
		// Device-side switch, so it has to be pushed before any kernel runs.
		gpu::setSym3x3InvUseDouble(cuda_ba_sym3x3_inv_use_double());
		solver_.initialize(vertexMapP_, vertexMapL_, vertexMapE_, edges2D_, edges3D_, relativePoseEdges_, kernels_);

		initialStats_ = { -1, 0, 0, 0 };
		stats_.clear();
	}

	void optimize(int niterations) override
	{
		const int maxq = 10;
		const double tau = 1e-5;

		double nu = 2;
		double lambda = 0;
		double F = 0;
		const double gain_threshold = cuda_ba_gain_threshold();
		const double max_lambda = cuda_ba_max_lambda();
		double previous_chi2 = -1;
		double visualF = 0;
		double relativePoseF = 0;
		bool reuseErrors = false;
		const auto initialPoses = maxMeanPoseDisplacement_ > 0
			? solver_.bodyPoses() : std::vector<BodyPose>{};

		// Levenberg-Marquardt iteration
		for (int iteration = 0; iteration < niterations; iteration++)
		{
			trace_cuda_ba("optimize iteration begin: iteration=" + std::to_string(iteration));
			if (iteration == 0)
				solver_.buildStructure();

			// 採用した試行の残差と投影点は、次の正規方程式の入力と同じ。
			if (!reuseErrors)
				F = solver_.computeErrors(&visualF, &relativePoseF);
			if (iteration == 0)
				initialStats_ = { -1, F, visualF, relativePoseF };
			trace_cuda_ba("optimize computeErrors end: iteration=" + std::to_string(iteration) +
				", initial_error=" + std::to_string(F) +
				", visual=" + std::to_string(visualF) +
				", relative=" + std::to_string(relativePoseF));

			solver_.buildSystem();
			trace_cuda_ba("optimize buildSystem end: iteration=" + std::to_string(iteration));
			
			if (iteration == 0)
				lambda = tau * solver_.maxDiagonal();
			// Apply ext prior after maxDiagonal() so the LM lambda seed reflects
			// the data Hessian rather than the prior-augmented diagonal.
			solver_.applyExtPriorIfEnabled();
			trace_cuda_ba("optimize lambda prepared: iteration=" + std::to_string(iteration) +
				", lambda=" + std::to_string(lambda));

			int q = 0;
			double rho = -1;
			bool finiteTrial = false;
			for (; q < maxq && rho < 0; q++)
			{
				// Stop before lambda stops being representable in `Scalar`; past that
				// the damped diagonal is Inf and every block inverse returns NaN.
				// rho is still negative here, so the outer test ends the solve.
				if (!(lambda <= max_lambda))
				{
					trace_cuda_ba("optimize lambda limit reached: iteration=" +
						std::to_string(iteration) + ", attempt=" + std::to_string(q) +
						", lambda=" + std::to_string(lambda) +
						", limit=" + std::to_string(max_lambda));
					break;
				}
				trace_cuda_ba("optimize LM attempt begin: iteration=" + std::to_string(iteration) +
					", attempt=" + std::to_string(q) +
					", lambda=" + std::to_string(lambda));
				solver_.push();

				solver_.setLambda(lambda);

				const bool success = solver_.solve();
				trace_cuda_ba(std::string("optimize solver end: iteration=") + std::to_string(iteration) +
					", attempt=" + std::to_string(q) +
					", success=" + (success ? "true" : "false"));
				if (!success)
				{
					// The linear solver writes the increment only on success. Do not
					// evaluate a stale or uninitialized candidate after a failed solve.
					trace_cuda_ba("optimize candidate evaluation skipped: iteration=" +
						std::to_string(iteration) + ", attempt=" + std::to_string(q) +
						", reason=linear_solve_failed");
					lambda *= nu;
					nu *= 2;
					solver_.restoreDiagonal();
					solver_.pop();
					continue;
				}

				solver_.update(minimumMonocularDepth_);
				trace_cuda_ba("optimize update end: iteration=" + std::to_string(iteration) +
					", attempt=" + std::to_string(q));

				double visualFhat = 0;
				double relativePoseFhat = 0;
				const double Fhat = solver_.computeErrors(&visualFhat, &relativePoseFhat);
				const double scale = solver_.computeScale(lambda) + 1e-3;
				rho = (F - Fhat) / scale;
				finiteTrial |= std::isfinite(rho) && std::isfinite(Fhat) && std::isfinite(scale);
				trace_cuda_ba("optimize rho evaluated: iteration=" + std::to_string(iteration) +
					", attempt=" + std::to_string(q) +
					", Fhat=" + std::to_string(Fhat) +
					", scale=" + std::to_string(scale) +
					", rho=" + std::to_string(rho) +
					", visual=" + std::to_string(visualFhat) +
					", relative=" + std::to_string(relativePoseFhat));

				// Before any accepted step, let LM retry with higher damping.
				// Later, reject once and stop at the last accepted state.
				if (rho > 0 && !initialPoses.empty() && exceedsPoseLimit(initialPoses, iteration))
					rho = iteration == 0 ? -1 : 0;

				if (rho > 0)
				{
					lambda *= clamp(attenuation(rho), 1./3, 2./3);
					nu = 2;
					F = Fhat;
					visualF = visualFhat;
					relativePoseF = relativePoseFhat;
					break;
				}
				else
				{
					lambda *= nu;
					nu *= 2;
					solver_.restoreDiagonal();
					solver_.pop();
				}
			}

			if (solver_.calibrating() && !finiteTrial)
				throw std::runtime_error("camera calibration has no finite LM trial");
			stats_.push_back({ iteration, F, visualF, relativePoseF });

			if (q == maxq || rho <= 0 || !std::isfinite(lambda))
				break;

			// Stop once the solve has converged, before lambda escalation can push
			// the damped system out of the range where the data Hessian survives.
			if (gain_threshold > 0 && previous_chi2 > 0 && std::isfinite(F) && F > 0)
			{
				const double gain = (previous_chi2 - F) / F;
				if (gain >= 0 && gain < gain_threshold)
				{
					trace_cuda_ba("optimize converged: iteration=" + std::to_string(iteration) +
						", chi2=" + std::to_string(F) +
						", gain=" + std::to_string(gain) +
						", threshold=" + std::to_string(gain_threshold));
					break;
				}
			}
			reuseErrors = rho > 0 && solver_.deterministicAccum();
			previous_chi2 = F;
		}

		solver_.finalize();
		solver_.getChiSqs(chiSqs_);
		solver_.getTimeProfile(timeProfile_);
	}

	void clear() override
	{
		vertexMapP_.clear();
		vertexMapL_.clear();
		vertexMapE_.clear();
		edges2D_.clear();
		edges3D_.clear();
		relativePoseEdges_.clear();
		edgeSet2D_.clear();
		edgeSet3D_.clear();
		relativePoseEdgeSet_.clear();
		initialStats_ = { -1, 0, 0, 0 };
		stats_.clear();
	}

	const BatchInfo& initialStatistics() const override
	{
		return initialStats_;
	}

	const BatchStatistics& batchStatistics() const override
	{
		return stats_;
	}

	const TimeProfile& timeProfile() const override
	{
		return timeProfile_;
	}

	double chiSquared(const BaseEdge* e) const override
	{
		return chiSqs_.count(e) ? chiSqs_.at(e) : 0;
	}

	~CudaBundleAdjustmentImpl()
	{
		clear();
	}

private:

	bool exceedsPoseLimit(const std::vector<BodyPose>& initial, int iteration)
	{
		const double mean = solver_.meanPoseDisplacement(initial);
		if (mean <= maxMeanPoseDisplacement_) return false;
		trace_cuda_ba("optimize displacement limit reached: iteration=" + std::to_string(iteration) +
			", mean_displacement=" + std::to_string(mean) +
			", limit=" + std::to_string(maxMeanPoseDisplacement_));
		return true;
	}

	static inline double attenuation(double x) { return 1 - std::pow(2 * x - 1, 3); }
	static inline double clamp(double v, double lo, double hi) { return std::max(lo, std::min(v, hi)); }

	CudaBlockSolver solver_;
	Scalar minimumMonocularDepth_ = 0;
	double maxMeanPoseDisplacement_ = 0;
	VertexMapP vertexMapP_;
	VertexMapL vertexMapL_;
	VertexMapE vertexMapE_;
	EdgeSet2D edges2D_;
	EdgeSet3D edges3D_;
	std::unordered_set<Edge2D*> edgeSet2D_;
	std::unordered_set<Edge3D*> edgeSet3D_;
	EdgeSetRelative relativePoseEdges_;
	std::unordered_set<RelativePoseEdge*> relativePoseEdgeSet_;
	RobustKernel kernels_[EDGE_TYPE_NUM];

	BatchInfo initialStats_{ -1, 0, 0, 0 };
	BatchStatistics stats_;
	TimeProfile timeProfile_;
	std::unordered_map<const BaseEdge*, double> chiSqs_;
};

CudaBundleAdjustment::Ptr CudaBundleAdjustment::create()
{
	return std::make_unique<CudaBundleAdjustmentImpl>();
}

CudaBundleAdjustment::~CudaBundleAdjustment()
{
}

} // namespace cuba
