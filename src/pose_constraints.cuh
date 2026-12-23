// SPDX-License-Identifier: Apache-2.0
// Included inside cuba::gpu after the block arithmetic helpers.
#pragma once

__device__ inline Vec6d worldPose(const Vec4d& q, const Vec3d& t)
{
	Vec4d inverse = q;
	for (int k = 0; k < 3; ++k)
		inverse[k] = -q[k];
	Vec3d p;
	rotate(inverse, t, p);
	const Scalar x = inverse[0], y = inverse[1], z = inverse[2], w = inverse[3];
	Vec6d world;
	for (int k = 0; k < 3; ++k)
		world[k] = -p[k];
	world[3] = atan2(2*(w*x+y*z), 1-2*(x*x+y*y));
	world[4] = asin(fmin(Scalar(1), fmax(Scalar(-1), 2*(w*y-z*x))));
	world[5] = atan2(2*(w*z+x*y), 1-2*(y*y+z*z));
	return world;
}

// B maps [dC_world, droll, dpitch, dyaw] to the left increment of pose_from_world.
// The angular columns are the negative body axes of the ZYX Euler differential.
// Translation in this convention is -R_cw dC, independent of rotation.
__device__ inline void poseBasis(const Vec4d& q, const Vec6d& world, int mask, Scalar* B)
{
	for (int k = 0; k < 36; ++k)
		B[k] = 0;
	if (!mask)
	{
		for (int k = 0; k < 6; ++k)
			B[7*k] = 1;
		return;
	}
	for (int k = 0; k < 3; ++k)
	{
		Vec3d axis, rotated;
		for (int j = 0; j < 3; ++j)
			axis[j] = j == k ? -1 : 0;
		rotate(q, axis, rotated);
		rotated.copyTo(B + 6*k + 3);
	}
	const Scalar cr = cos(world[3]), sr = sin(world[3]), cp = cos(world[4]);
	B[18] = -1;
	B[25] = -cr;
	B[26] = sr;
	B[30] = sin(world[4]);
	B[31] = -sr*cp;
	B[32] = -cr*cp;
	for (int k = 0; k < 6; ++k)
		if (mask & (1 << k))
			for (int j = 0; j < 6; ++j)
				B[6*k+j] = 0;
}

__global__ void buildPoseBasis(int n, const int* masks, const Vec4d* q, const Vec3d* t,
	PxPBlockPtr basis, Px1BlockPtr state, Px1BlockPtr initial, bool first)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	Vec6d world;
	if (masks[i])
	{
		world = worldPose(q[i], t[i]);
		world.copyTo(state.at(i));
		if (first)
			world.copyTo(initial.at(i));
	}
	poseBasis(q[i], world, masks[i], basis.at(i));
}

// Project the damped Schur system as B^T H B, B^T b. Retain the symbolic
// sparsity pattern by giving each excluded coordinate an isolated unit pivot.
__global__ void reducePoseRows(int n, const int* masks, PxPBlockPtr basis,
	const int* rows, const int* cols, PxPBlockPtr H, Px1BlockPtr b)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	Scalar rhs[6];
	MatTMulVec<6,6>(basis.at(i), b.at(i), rhs, 1);
	copy<6>(rhs, b.at(i));
	const int end = rows ? rows[i+1] : i+1;
	for (int k = rows ? rows[i] : i; k < end; ++k)
	{
		const int j = cols ? cols[k] : i;
		if (!(masks[i] | masks[j]))
			continue;
		Scalar tmp[36];
		MatMulMat<6,6,6>(H.at(k), basis.at(j), tmp);
		MatTMulMat<6,6,6>(basis.at(i), tmp, H.at(k), 1);
		if (j == i)
			for (int a = 0; a < 6; ++a)
				if (masks[i] & (1 << a))
					H.at(k)[7*a] = 1;
	}
}

__global__ void recoverPoseStep(int n, const int* masks, PxPBlockPtr basis,
	Px1BlockPtr x, Px1BlockPtr step)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n || !masks[i])
		return;
	copy<6>(x.at(i), step.at(i));
	MatMulVec<6,6>(basis.at(i), step.at(i), x.at(i));
}

// The SE(3) exponential agrees only to first order. Retract the actual trial
// point in the constrained chart before residual evaluation, including retries.
__global__ void retractPoseStep(int n, const int* masks, Px1BlockPtr initial,
	Px1BlockPtr state, Px1BlockPtr step, Vec4d* q, Vec3d* t)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n || !masks[i])
		return;
	Vec6d v;
	for (int k = 0; k < 6; ++k)
		v[k] = masks[i] & (1 << k) ? initial.at(i)[k] : state.at(i)[k] + step.at(i)[k];
	const Scalar cr = cos(v[3]/2), sr = sin(v[3]/2);
	const Scalar cp = cos(v[4]/2), sp = sin(v[4]/2);
	const Scalar cy = cos(v[5]/2), sy = sin(v[5]/2);
	Vec4d inverse;
	inverse[0] = cr*sp*sy - sr*cp*cy;
	inverse[1] = -cr*sp*cy - sr*cp*sy;
	inverse[2] = sr*sp*cy - cr*cp*sy;
	inverse[3] = cr*cp*cy + sr*sp*sy;
	normalizeQuaternion(inverse, q[i]);
	Vec3d neg;
	for (int k = 0; k < 3; ++k)
		neg[k] = -v[k];
	rotate(q[i], neg, t[i]);
}

void PoseConstraints::prepare(const GpuVec4d& q, const GpuVec3d& t, bool first)
{
	const int n = this->masks.size();
	if (first)
	{
		this->initial.resize(n);
		this->state.resize(n);
		this->basis.resize(n);
		this->step.resize(n);
	}
	buildPoseBasis<<<divUp(n,128),128>>>(n, this->masks.data(), q.data(), t.data(),
		this->basis, this->state, this->initial, first);
	CUDA_CHECK(cudaGetLastError());
}

void PoseConstraints::reduce(GpuHscBlockMat& H, GpuPx1BlockVec& b)
{
	const int n = this->masks.size();
	reducePoseRows<<<divUp(n,128),128>>>(n, this->masks.data(), this->basis,
		H.outerIndices(), H.innerIndices(), H, b);
	CUDA_CHECK(cudaGetLastError());
}

void PoseConstraints::solveDiagonal(const GpuPxPBlockVec& H, const GpuPx1BlockVec& b, GpuPx1BlockVec& x)
{
	const int n = this->masks.size();
	this->diagonal.resize(n);
	this->rhs.resize(n);
	H.copyTo(this->diagonal);
	b.copyTo(this->rhs);
	reducePoseRows<<<divUp(n,128),128>>>(n, this->masks.data(), this->basis,
		nullptr, nullptr, this->diagonal, this->rhs);
	CUDA_CHECK(cudaGetLastError());
	solveDiagonalSystem(this->diagonal, this->rhs, x);
	this->recover(x);
}

void PoseConstraints::recover(GpuPx1BlockVec& x)
{
	const int n = this->masks.size();
	recoverPoseStep<<<divUp(n,128),128>>>(n, this->masks.data(), this->basis, x, this->step);
	CUDA_CHECK(cudaGetLastError());
}

void PoseConstraints::retract(GpuVec4d& q, GpuVec3d& t)
{
	const int n = this->masks.size();
	retractPoseStep<<<divUp(n,128),128>>>(n, this->masks.data(), this->initial,
		this->state, this->step, q.data(), t.data());
	CUDA_CHECK(cudaGetLastError());
}
