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

#ifndef __CUDA_BUNDLE_ADJUSTMENT_H__
#define __CUDA_BUNDLE_ADJUSTMENT_H__

#include "cuda_bundle_adjustment_types.h"

namespace cuba
{

/** @brief CUDA implementation of Bundle Adjustment.

The class implements a Bundle Adjustment algorithm with CUDA.
It optimizes camera poses and landmarks (3D points) represented by a graph.

@attention This class doesn't take responsibility for deleting pointers to vertices and edges
added in the graph.

*/
class CudaBundleAdjustment
{
public:

	using Ptr = UniquePtr<CudaBundleAdjustment>;

	/** @brief Creates an instance of CudaBundleAdjustment.
	*/
	static Ptr create();

	/** @brief Adds a pose vertex to the graph.
	*/
	virtual void addPoseVertex(PoseVertex* v) = 0;

	/** @brief Adds a landmark vertex to the graph.
	*/
	virtual void addLandmarkVertex(LandmarkVertex* v) = 0;

	/** @brief Adds a per-camera extrinsics vertex to the graph.
	*/
	virtual void addExtrinsicsVertex(ExtrinsicsVertex* v) = 0;

	/** @brief Adds an edge with monocular observation to the graph.
	*/
	virtual void addMonocularEdge(MonoEdge* e) = 0;

	/** @brief Adds an edge with stereo observation to the graph.
	*/
	virtual void addStereoEdge(StereoEdge* e) = 0;

	/** @brief Adds a pose-pose relative prior edge to the graph.
	*/
	virtual void addRelativePoseEdge(RelativePoseEdge* e) = 0;

	/** @brief Returns the pose vertex with specified id.
	*/
	virtual PoseVertex* poseVertex(int id) const = 0;

	/** @brief Returns the landmark vertex with specified id.
	*/
	virtual LandmarkVertex* landmarkVertex(int id) const = 0;

	/** @brief Returns the extrinsics vertex with specified id (nullptr if missing).
	*/
	virtual ExtrinsicsVertex* extrinsicsVertex(int id) const = 0;

	/** @brief Removes a pose vertex from the graph.
	*/
	virtual void removePoseVertex(PoseVertex* v) = 0;

	/** @brief Removes a landmark vertex from the graph.
	*/
	virtual void removeLandmarkVertex(LandmarkVertex* v) = 0;

	/** @brief Removes an edge from the graph.
	*/
	virtual void removeEdge(BaseEdge* e) = 0;

	/** @brief Returns the number of poses in the graph.
	*/
	virtual size_t nposes() const = 0;

	/** @brief Returns the number of landmarks in the graph.
	*/
	virtual size_t nlandmarks() const = 0;

	/** @brief Returns the total number of edges in the graph.
	*/
	virtual size_t nedges() const = 0;

	/** @brief Sets robust kernels to specified edges.
	*/
	virtual void setRobustKernels(RobustKernelType kernelType, double delta, EdgeType edgeType) = 0;

	/** @brief Enables deterministic atomic accumulation on the joint extrinsics path.

	When enabled, the Hpp[iPExt] block accumulation inside `buildSystem()` routes through a
	fixed-point int64 atomicAdd buffer (see `deterministic_atomics.cuh`) and is converted back
	to double after each LM iteration. This makes the ext-range Hpp slots bit-identical across
	runs. The flag only has effect when joint extrinsics optimization is active
	(`TRIORB_OPTIMIZE_EXTRINSICS_JOINT=1`); otherwise it is a no-op.

	Default: disabled (legacy non-deterministic `atomicAdd(double*)` path).

	@param enabled true to enable the deterministic path.
	*/
	virtual void setDeterministicAccum(bool enabled) = 0;

	/** @brief Initializes the graph.
	*/
	virtual void initialize() = 0;

	/** @brief Optimizes the graph.
	@param niterations number of iterations for Levenberg-Marquardt algorithm.
	*/
	virtual void optimize(int niterations) = 0;

	/** @brief Clears the graph.
	*/
	virtual void clear() = 0;

	/** @brief Returns the post-update statistics, one entry per LM iteration.
	*/
	virtual const BatchStatistics& batchStatistics() const = 0;

	/** @brief Returns the time profile.
	*/
	virtual const TimeProfile& timeProfile() const = 0;

	/** @brief Returns the Chi-squared of the edge.
	@note Returns 0 if the edge is inactive (pose, landmark and intrinsics are all fixed).
	*/
	virtual double chiSquared(const BaseEdge* e) const = 0;

	/** @brief the destructor.
	*/
	virtual ~CudaBundleAdjustment();

	/** @brief Returns the objective before the first LM update, or zero before optimization.
	Iteration -1 identifies the initial state and does not count as an LM iteration.
	*/
	virtual const BatchInfo& initialStatistics() const = 0;

	/** @brief Limit landmark steps approaching a monocular camera during joint BA.
	@param depth Finite, nonnegative camera-space Z in scene units. Zero (default)
	leaves the step unchanged. Throws std::invalid_argument for invalid values.
	Each trial makes two passes, projecting each free point onto the most
	violated camera plane in each pass if needed.
	This does not guarantee feasibility in every view.
	*/
	virtual void setMinimumMonocularDepth(double depth) = 0;

	/** @brief Limit movement of body centers during optimization.
	@param metres Finite nonnegative limit on mean world-space displacement from
	the start of optimize(). Zero (default) disables the check. Only active
	bodies moving more than 1e-9 m or turning more than 1e-9 degrees count.
	An excessive first step is retried with more damping. Later violations
	stop the solve at the last accepted state.
	@throws std::invalid_argument for negative or nonfinite limits.
	*/
	virtual void setMaxMeanPoseDisplacement(double metres) = 0;
};

} // namespace cuba

#endif // !__CUDA_BUNDLE_ADJUSTMENT_H__
