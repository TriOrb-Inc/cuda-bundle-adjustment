// SPDX-License-Identifier: Apache-2.0
// Included inside cuba::gpu after the projection and block arithmetic helpers.
#pragma once

// The two camera blocks are additive corrections, not poses. Keeping the
// distortion step in thousandths puts its projected derivative near one pixel.
constexpr Scalar DISTORTION_UNIT = Scalar(1e-3);

__global__ void syncIntrinsicsKernel(int nedges, const Vec4d* increments, const int* cameraIds,
	const Vec5d* originalCameras, const Vec4d* originalDistortions,
	Vec5d* cameras, Vec4d* distortions, int dofs)
{
	const int edge = blockIdx.x * blockDim.x + threadIdx.x;
	if (edge >= nedges || cameraIds[edge] < 0)
		return;

	const int slot = cameraIds[edge];
	Vec5d camera = originalCameras[edge];
	applyIntrinsicCorrection(camera.data, increments[slot], dofs);
	cameras[edge] = camera;
	if (dofs == 8)
	{
		const Vec4d& initial = originalDistortions[edge];
		if (squaredNorm(initial) == 0) return; // A pinhole edge has no distortion variables.
		for (int k = 0; k < 4; ++k)
			distortions[edge][k] = initial[k] + DISTORTION_UNIT * increments[slot + 1][k];
	}
}

// r = projected - measured, and the solver assembles (-dr/dx)^T W r.
// J_K columns are cx,cy and optional shared or separate focal corrections.
// J_D columns are k1..k4. Zero padding
// allows both blocks to use the existing 6x6 Schur and LM operations.
__device__ inline void intrinsicJacobians(const Vec3d& Xc, const Vec5d& camera,
	const Vec4d* distortion, int dofs, MatView2x6d JK, MatView2x6d JD)
{
	JK(0, 0) = -1;
	JK(1, 1) = -1;
	if (dofs == 2) return;

	const Scalar radius = sqrt(Xc[0] * Xc[0] + Xc[1] * Xc[1]);
	if (distortion == nullptr || squaredNorm(*distortion) == 0 || radius < Scalar(1e-10))
	{
		JK(0, 2) = -Xc[0] / Xc[2];
		JK(1, focalYColumn(dofs)) = -Xc[1] / Xc[2];
		return;
	}
	const Scalar theta = atan2(radius, Xc[2]);
	const Scalar theta2 = theta * theta;
	Scalar radial = theta;
	Scalar power = theta * theta2;
	for (int k = 0; k < 4; ++k)
	{
		radial += (*distortion)[k] * power;
		if (dofs == 8)
		{
			const Scalar scale = -DISTORTION_UNIT * power / radius;
			JD(0, k) = camera[0] * Xc[0] * scale;
			JD(1, k) = camera[1] * Xc[1] * scale;
		}
		power *= theta2;
	}
	JK(0, 2) = -Xc[0] * radial / radius;
	JK(1, focalYColumn(dofs)) = -Xc[1] * radial / radius;
}

// These blocks are shared by many edges of one camera. Both accumulation
// modes use the same slots, including direct pose-camera and K-D couplings.
template <int MDIM>
struct CameraNormalEquation
{
	PxPBlockPtr Hpp_, direct_;
	Px1BlockPtr bp_;
	PxLBlockPtr Hpl_;
	long long *HppInt_, *directInt_, *bpInt_, *HplInt_;
	Scalar weight_;

	template <int Cols>
	__device__ inline void addProduct(int slot, const Scalar* lhs, const Scalar* rhs,
		BlockPtr<Scalar, PDIM, Cols> matrix, long long* mirror)
	{
		if (slot < 0) return;
		if (mirror)
			MatTMulMatDet<PDIM, MDIM, Cols>(lhs, rhs, mirror + slot * PDIM * Cols, this->weight_);
		else
			MatTMulMat<PDIM, MDIM, Cols, ACCUM_ATOMIC>(lhs, rhs, matrix.at(slot), this->weight_);
	}

	__device__ inline void addDirect(int slot, const Scalar* lhs, const Scalar* rhs)
	{
		this->addProduct(slot, lhs, rhs, this->direct_, this->directInt_);
	}

	__device__ inline void add(int slot, int landmarkSlot, int bodySlot, int flag,
		const Scalar* J, const Scalar* JP, const Scalar* JL, const Scalar* error)
	{
		this->addProduct(slot, J, J, this->Hpp_, this->HppInt_);
		if (this->bpInt_)
			MatTMulVecDet<PDIM, MDIM>(J, error, this->bpInt_ + slot * PDIM, this->weight_);
		else
			MatTMulVec<PDIM, MDIM, ACCUM_ATOMIC>(J, error, this->bp_.at(slot), this->weight_);
		if (!(flag & EDGE_FLAG_FIXED_P))
			this->addDirect(bodySlot, JP, J);
		if (!(flag & EDGE_FLAG_FIXED_L))
			this->addProduct(landmarkSlot, J, JL, this->Hpl_, this->HplInt_);
	}
};
