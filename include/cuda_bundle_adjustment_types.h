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

#ifndef __CUDA_BUNDLE_ADJUSTMENT_TYPES_H__
#define __CUDA_BUNDLE_ADJUSTMENT_TYPES_H__

#include <array>
#include <vector>
#include <string>
#include <map>
#include <unordered_set>
#include <memory>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace cuba
{

////////////////////////////////////////////////////////////////////////////////////
// Type alias
////////////////////////////////////////////////////////////////////////////////////

template <class T, int N>
using Array = Eigen::Matrix<T, N, 1>;

template <class T>
using Set = std::unordered_set<T>;

template <class T>
using UniquePtr = std::unique_ptr<T>;

////////////////////////////////////////////////////////////////////////////////////
// Camera parameters
////////////////////////////////////////////////////////////////////////////////////

/** @brief Camera parameters struct.
*/
struct CameraParams
{
	double fx;               //!< focal length x (pixel)
	double fy;               //!< focal length y (pixel)
	double cx;               //!< principal point x (pixel)
	double cy;               //!< principal point y (pixel)
	double bf;               //!< stereo baseline times fx

	/** @brief The constructor.
	*/
	CameraParams() : fx(0), fy(0), cx(0), cy(0), bf(0) {}
};

////////////////////////////////////////////////////////////////////////////////////
// Edge
////////////////////////////////////////////////////////////////////////////////////

struct PoseVertex;
struct LandmarkVertex;
struct ExtrinsicsVertex;
struct RelativePoseEdge;

/** @brief Base edge struct.
*/
struct BaseEdge
{
	/** @brief Returns the connected pose vertex.
	*/
	virtual PoseVertex* poseVertex() const = 0;

	/** @brief Returns the connected landmark vertex.
	*/
	virtual LandmarkVertex* landmarkVertex() const = 0;

	/** @brief Returns the connected extrinsics vertex (nullptr if unused).
	*/
	virtual ExtrinsicsVertex* extrinsicsVertex() const { return nullptr; }

	/** @brief Returns the dimension of measurement.
	*/
	virtual int dim() const = 0;

	/** @brief the destructor.
	*/
	virtual ~BaseEdge() {}
};

/** @brief Edge with N-dimensional measurement.
@tparam DIM dimension of the measurement vector.
*/
template <int DIM>
struct Edge : BaseEdge
{
	using Measurement = Array<double, DIM>;
	using Information = double;

	/** @brief The constructor.
	*/
	Edge() : measurement(Measurement()), information(Information()),
		vertexP(nullptr), vertexL(nullptr), vertexE(nullptr), hasExtrinsics(false),
		q_ext(Eigen::Quaterniond::Identity()), t_ext(Eigen::Vector3d::Zero()),
		hasDistortion(false), distortion{0, 0, 0, 0}, hasCamera(false), camera() {}

	/** @brief The constructor.
	@param m measurement vector.
	@param I information matrix.
	@param vertexP connected pose vertex.
	@param vertexL connected landmark vertex.
	*/
	Edge(const Measurement& m, Information I, PoseVertex* vertexP, LandmarkVertex* vertexL) :
		measurement(m), information(I), vertexP(vertexP), vertexL(vertexL), vertexE(nullptr),
		hasExtrinsics(false), q_ext(Eigen::Quaterniond::Identity()), t_ext(Eigen::Vector3d::Zero()),
		hasDistortion(false), distortion{0, 0, 0, 0}, hasCamera(false), camera() {}

	/** @brief Returns the connected pose vertex.
	*/
	PoseVertex* poseVertex() const override { return vertexP; }

	/** @brief Returns the connected landmark vertex.
	*/
	LandmarkVertex* landmarkVertex() const override { return vertexL; }

	/** @brief Returns the connected extrinsics vertex (nullptr if unused).
	*/
	ExtrinsicsVertex* extrinsicsVertex() const override { return vertexE; }

	/** @brief Returns the dimension of measurement.
	*/
	int dim() const override { return DIM; }

	Measurement measurement; //!< measurement vector.
	Information information; //!< information matrix (represented by a scalar for performance).
	PoseVertex* vertexP;     //!< connected pose vertex.
	LandmarkVertex* vertexL; //!< connected landmark vertex.
	ExtrinsicsVertex* vertexE; //!< connected per-camera extrinsics vertex (nullptr if unused).

	// Per-edge extrinsics: camera_optical_from_body transform.
	// When hasExtrinsics is true, projection uses:
	//   p_cam = R_ext * (R_body * Xw + t_body) + t_ext
	// instead of:
	//   p_cam = R_body * Xw + t_body
	// When vertexE != nullptr, vertexE->q / vertexE->t override q_ext / t_ext
	// at solver-initialize time (per-camera shared extrinsics).
	bool hasExtrinsics;
	Eigen::Quaterniond q_ext;  //!< rotation component of camera_from_body extrinsics.
	Eigen::Vector3d t_ext;     //!< translation component of camera_from_body extrinsics.

	// Per-edge distortion: Kannala-Brandt equidistant model coefficients.
	// When hasDistortion is true, projection uses the equidistant model:
	//   θ = atan2(√(X²+Y²), Z)
	//   θ_d = θ + k1·θ³ + k2·θ⁵ + k3·θ⁷ + k4·θ⁹
	//   u = fx · θ_d · X/√(X²+Y²) + cx
	// instead of pinhole: u = fx · X/Z + cx
	bool hasDistortion;
	double distortion[4];  //!< [k1, k2, k3, k4]

	// Optional per-edge camera intrinsics. This is required for body-pose-centric
	// multi-camera BA where one body pose vertex may feed observations from
	// cameras with different fx/fy/cx/cy.
	bool hasCamera;
	CameraParams camera;
};

/** @brief Edge with 2-dimensional measurement (monocular observation).
*/
using MonoEdge = Edge<2>;

/** @brief Edge with 3-dimensional measurement (stereo observation).
*/
using StereoEdge = Edge<3>;

/** @brief Edge types
*/
enum class EdgeType
{
	MONOCULAR = 0,
	STEREO    = 1,
	COUNT     = 2
};

////////////////////////////////////////////////////////////////////////////////////
// Vertex
////////////////////////////////////////////////////////////////////////////////////

/** @brief Pose vertex struct.
*/
struct PoseVertex
{
	using Quaternion = Eigen::Quaterniond;
	using Rotation = Quaternion;
	using Translation = Array<double, 3>;

	/** @brief The constructor.
	*/
	PoseVertex() : q(Rotation()), t(Translation()), fixed(false), id(-1), iP(-1) {}

	/** @brief The constructor.
	@param id ID of the vertex.
	@param q rotational component of the pose, represented by quaternions.
	@param t translational component of the pose.
	@param camera camera parameters of the view.
	@param fixed if true, the state variables are fixed during optimization.
	*/
	PoseVertex(int id, const Rotation& q, const Translation& t, const CameraParams& camera, bool fixed = false)
		: q(q), t(t), camera(camera), fixed(fixed), id(id), iP(-1) {}

	Rotation q;              //!< rotational component of the pose, represented by quaternions.
	Translation t;           //!< translational component of the pose.
	CameraParams camera;     //!< camera parameters.
	bool fixed;              //!< if true, the state variables are fixed during optimization.
	int id;                  //!< ID of the vertex.
	int iP;                  //!< ID of the vertex (internally used).
	// Bits 0..5 lock X, Y, Z, roll, pitch, yaw of the inverse (world-from-pose) transform.
	unsigned int fixedDofMask = 0;
	Set<BaseEdge*> edges;    //!< connected edges.
	Set<RelativePoseEdge*> relativePoseEdges; //!< connected pose-pose relative prior edges.
};

/** @brief Pose-pose relative prior edge for Full BA shape preservation.
*/
struct RelativePoseEdge
{
	using Rotation = Eigen::Quaterniond;
	using Translation = Array<double, 3>;

	/** @brief The constructor.
	*/
	RelativePoseEdge()
		: fromVertex(nullptr), toVertex(nullptr), q_rel(Rotation::Identity()),
		  t_rel(Translation::Zero()), translationInformation(0), rotationInformation(0),
		  residualDofMask(0x3f), robustKernelType(0), factorWeight(1),
		  robustDeltaSquared(1) {}

	/** @brief The constructor.
	@param from connected source pose vertex.
	@param to connected target pose vertex.
	@param q measured relative rotation from source pose to target pose.
	@param t measured relative translation from source pose to target pose.
	@param translation_info translation information scalar.
	@param rotation_info rotation information scalar.
	*/
	RelativePoseEdge(PoseVertex* from, PoseVertex* to, const Rotation& q, const Translation& t,
		double translation_info, double rotation_info, unsigned int residual_dof_mask = 0x3f,
		int robust_kernel_type = 0, double factor_weight = 1,
		double robust_delta_squared = 1)
		: fromVertex(from), toVertex(to), q_rel(q), t_rel(t),
		  translationInformation(translation_info), rotationInformation(rotation_info),
		  residualDofMask(residual_dof_mask), robustKernelType(robust_kernel_type),
		  factorWeight(factor_weight), robustDeltaSquared(robust_delta_squared) {}

	PoseVertex* fromVertex;         //!< source pose vertex.
	PoseVertex* toVertex;           //!< target pose vertex.
	Rotation q_rel;                 //!< measured relative rotation.
	Translation t_rel;              //!< measured relative translation.
	double translationInformation;   //!< scalar weight for translation residual.
	double rotationInformation;      //!< scalar weight for rotation residual.
	unsigned int residualDofMask;    //!< [rx,ry,rz,tx,ty,tz] residual bit mask.
	int robustKernelType;            //!< 0=legacy none, 1=relative-only Cauchy.
	double factorWeight;             //!< objective/quadratic form multiplier.
	double robustDeltaSquared;       //!< squared Cauchy scale in normalized residual units.
};

/** @brief Landmark vertex struct.
*/
struct LandmarkVertex
{
	using Point3D = Array<double, 3>;

	/** @brief The constructor.
	*/
	LandmarkVertex() : Xw(Point3D()), fixed(false), id(-1), iL(-1) {}

	/** @brief The constructor.
	@param id ID of the vertex.
	@param Xw 3D position of the landmark.
	@param fixed if true, the state variables are fixed during optimization.
	*/
	LandmarkVertex(int id, const Point3D& Xw, bool fixed = false)
		: Xw(Xw), fixed(fixed), id(id), iL(-1) {}

	Point3D Xw;              //!< 3D position of the landmark.
	bool fixed;              //!< if true, the state variables are fixed during optimization.
	int id;                  //!< ID of the vertex.
	int iL;                  //!< ID of the vertex (internally used).
	Set<BaseEdge*> edges;    //!< connected edges.
};

/** @brief Per-camera extrinsics vertex (6-DOF SE(3), stored as quaternion + translation).

The extrinsics represent `camera_optical_from_body` and are shared by every edge
belonging to the same physical camera. When `fixed == true` the vertex is held
constant and its values are routed through the per-edge `q_exts_`/`t_exts_` path
without contributing to the optimization (this is the P1.1 behavior).

When `fixed == false` (Option A, joint solve, enabled via `TRIORB_OPTIMIZE_EXTRINSICS_JOINT=1`)
the vertex is appended to the pose vertex array after body poses and is updated
via the same SE(3) retraction as body poses. In that mode `iP` holds the slot
index inside the unified pose vertex array; `iE` is kept for backward
compatibility with older diagnostic paths that read the extrinsics enumeration
order, but production code should rely on `iP`.
*/
struct ExtrinsicsVertex
{
	using Rotation = Eigen::Quaterniond;
	using Translation = Array<double, 3>;

	ExtrinsicsVertex() : q(Rotation::Identity()), t(Translation::Zero()), fixed(true), id(-1), iE(-1), iP(-1) {}

	ExtrinsicsVertex(int id, const Rotation& q, const Translation& t, bool fixed = true)
		: q(q), t(t), fixed(fixed), id(id), iE(-1), iP(-1) {}

	Rotation q;              //!< rotation component (unit quaternion).
	Translation t;           //!< translation component.
	bool fixed;              //!< if true, the state variables are fixed during optimization.
	int id;                  //!< ID of the vertex (external).
	// A camera can refine either its rigid transform or its shared monocular
	// calibration. 2 = center, 3 adds a common focal correction in pixels,
	// 4 uses independent fx/fy corrections, and 8 also estimates k1..k4.
	int intrinsicDofs = 0;
	std::array<double, 8> intrinsics{};  //!< fx, fy, cx, cy, k1, k2, k3, k4
	int iE;                  //!< legacy enumeration index (kept for diagnostic use).
	int iP;                  //!< slot in the unified verticesP_ array (body poses first, ext after). -1 when fixed.
	Set<BaseEdge*> edges;    //!< connected edges.
};

////////////////////////////////////////////////////////////////////////////////////
// Robust kernel
////////////////////////////////////////////////////////////////////////////////////
enum class RobustKernelType
{
	NONE  = 0,
	HUBER = 1,
	TUKEY = 2,
};

////////////////////////////////////////////////////////////////////////////////////
// Statistics
////////////////////////////////////////////////////////////////////////////////////

/** @brief information about optimization.
*/
struct BatchInfo
{
	int iteration;           //!< iteration number
	double chi2;             //!< total chi2 (objective function value)
	double visualChi2;       //!< robust visual-only objective component.
	double relativePoseChi2; //!< relative-pose-only objective component.
};

using BatchStatistics = std::vector<BatchInfo>;

/** @brief Time profile.
*/
using TimeProfile = std::map<std::string, double>;

////////////////////////////////////////////////////////////////////////////////////
// Type alias
////////////////////////////////////////////////////////////////////////////////////

using VertexP = PoseVertex;
using VertexL = LandmarkVertex;
using Edge2D = MonoEdge;
using Edge3D = StereoEdge;

} // namespace cuba

#endif // !__CUDA_BUNDLE_ADJUSTMENT_TYPES_H__
