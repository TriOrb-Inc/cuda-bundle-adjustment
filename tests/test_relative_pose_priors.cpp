// SPDX-License-Identifier: Apache-2.0

#include "cuda_block_solver.h"
#include "sparse_block_matrix.h"

#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace
{
using namespace cuba;
using Pose = Eigen::Isometry3d;
using Poses = std::array<Pose, 2>;
using Error = Eigen::Matrix<double, 6, 1>;
using Jacobian = Eigen::Matrix<double, 6, 12>;
using Block = Eigen::Matrix<Scalar, 6, 6>;

struct System
{
	Eigen::Matrix<double, 12, 12> H;
	Eigen::Matrix<double, 12, 1> b;
};

Pose perturb(int axis, double amount)
{
	Pose delta = Pose::Identity();
	if (axis < 3)
		delta.rotate(Eigen::AngleAxisd(amount, Eigen::Vector3d::Unit(axis)));
	else
		delta.translation()[axis - 3] = amount;
	return delta;
}

double yaw(const Pose& pose)
{
	return std::atan2(pose(1, 0), pose(0, 0));
}

Error residual(const Poses& poses, int from, const Pose& measurement, int mask)
{
	const Pose predicted = poses[from] * poses[1 - from].inverse();
	const Eigen::Quaterniond q(measurement.linear().transpose() * predicted.linear());
	Error error;
	error.head<3>() = (q.w() < 0 ? -2.0 : 2.0) * q.vec();
	error.tail<3>() = predicted.translation() - measurement.translation();
	if (mask == 0x1c)
	{
		const double angle = yaw(predicted) - yaw(measurement);
		error.head<3>() << 0, 0, std::atan2(std::sin(angle), std::cos(angle));
	}
	return error;
}

// Differentiate the residual in double precision using left pose increments.
// Keep the columns in vertex order even when the edge is reversed.
System reference(const Poses& poses, int from, const Pose& measurement, int mask)
{
	constexpr double step = 1e-5;
	Jacobian J;
	for (int col = 0; col < 12; ++col)
	{
		auto plus = poses, minus = poses;
		plus[col / 6] = perturb(col % 6, step) * poses[col / 6];
		minus[col / 6] = perturb(col % 6, -step) * poses[col / 6];
		J.col(col) = (residual(plus, from, measurement, mask) -
			residual(minus, from, measurement, mask)) / (2 * step);
	}
	Error weights;
	for (int i = 0; i < 6; ++i)
		weights[i] = mask & (1 << i) ? (i < 3 ? 2.0 : 5.0) : 0.0;
	const Jacobian weighted = weights.asDiagonal() * J;
	return {J.transpose() * weighted, -weighted.transpose() * residual(poses, from, measurement, mask)};
}

Vec4d rotation(const Pose& p)
{
	return Vec4d(Eigen::Quaterniond(p.linear()).coeffs().data());
}

Vec3d translation(const Pose& p)
{
	return Vec3d(p.translation().data());
}

void check(cudaError_t status)
{
	if (status != cudaSuccess)
		throw std::runtime_error(cudaGetErrorString(status));
}

// Use the solver's actual sparse conversion. Upper blocks are row-ordered,
// but the coefficients within each 6x6 block are stored column by column.
System readSystem(const GpuPxPBlockVec& hpp, const GpuPx1BlockVec& bp, const GpuHscBlockMat& direct)
{
	HschurSparseBlockMatrix h;
	h.resize(2, 2);
	h.resizeNonzeros(3);
	Eigen::Map<Eigen::Vector3i>(h.outerIndices()) << 0, 2, 3;
	Eigen::Map<Eigen::Vector3i>(h.innerIndices()) << 0, 1, 1;
	h.convertBSRToCSR();
	GpuVec1i lookup;
	lookup.assign(h.nnzSymm(), h.BSR2CSR());
	GpuVec1d values(h.nnzSymm());
	gpu::convertHschureBSRToCSR(direct, lookup, values);
	check(cudaDeviceSynchronize());

	Scalar csr[144], diagonal[72], rhs[12];
	check(cudaMemcpy(csr, values.data(), sizeof(csr), cudaMemcpyDeviceToHost));
	check(cudaMemcpy(diagonal, hpp.values(), sizeof(diagonal), cudaMemcpyDeviceToHost));
	check(cudaMemcpy(rhs, bp.values(), sizeof(rhs), cudaMemcpyDeviceToHost));
	System result;
	for (int row = 0; row < 12; ++row)
	{
		for (int i = h.rowPtr()[row]; i < h.rowPtr()[row + 1]; ++i)
			result.H(row, h.colInd()[i]) = csr[i];
		result.b[row] = rhs[row];
	}
	result.H.topLeftCorner<6, 6>() = Eigen::Map<Block>(diagonal).cast<double>();
	result.H.bottomRightCorner<6, 6>() = Eigen::Map<Block>(diagonal + 36).cast<double>();
	return result;
}

System assemble(const Poses& p, int from, const Pose& measurement, int mask, bool deterministic, Scalar* cost = nullptr)
{
	GpuVec4d q, measuredQ;
	GpuVec3d t, measuredT;
	GpuVec4i edges;
	GpuVec2d information, config;
	GpuVec1i slots, masks, kernels;
	const Vec4d rotations[] = {rotation(p[0]), rotation(p[1])};
	const Vec3d translations[] = {translation(p[0]), translation(p[1])};
	const int endpoints[] = {from, 1 - from, from, 1 - from};
	const Scalar weights[] = {2, 5}, robust[] = {1, 1};
	const int slot = 1, kernel = 0;
	q.assign(2, rotations);
	t.assign(2, translations);
	measuredQ.assign(1, rotation(measurement).data);
	measuredT.assign(1, translation(measurement).data);
	edges.assign(1, endpoints);
	information.assign(1, weights);
	config.assign(1, robust);
	slots.assign(1, &slot);
	masks.assign(1, &mask);
	kernels.assign(1, &kernel);

	GpuVec6d errors(1);
	GpuVec1d chi(1);
	const Scalar chi2 = gpu::computeRelativePosePriorErrors(q, t, edges, measuredQ, measuredT, information,
		masks, kernels, config, errors, chi.data());
	if (cost)
		*cost = chi2;

	GpuPxPBlockVec hpp(2);
	GpuPx1BlockVec bp(2);
	GpuHscBlockMat direct(2, 2);
	direct.resizeNonZeros(3);
	hpp.fillZero();
	bp.fillZero();
	direct.fillZero();
	DeviceBuffer<long long> h(72), b(12), cross(108);
	h.fillZero();
	b.fillZero();
	cross.fillZero();
	gpu::constructRelativePosePriorQuadraticForm(q, t, measuredQ, measuredT, errors, edges,
		information, slots, masks, kernels, config, hpp, bp, direct, deterministic ? h.data() : nullptr,
		deterministic ? b.data() : nullptr, deterministic ? cross.data() : nullptr);
	if (deterministic)
	{
		gpu::convertFixedPointSystem(h.data(), hpp.values(), hpp.elemSize(), b.data(), bp.values(), bp.elemSize());
		gpu::convertFixedPointHscDirect(cross.data(), direct, direct.nnz());
	}
	return readSystem(hpp, bp, direct);
}

bool verify(double offset, int from, int mask, bool deterministic)
{
	Poses poses = {perturb(2, 0.52) * perturb(0, -0.24), perturb(1, 0.32) * perturb(2, -0.36)};
	poses[0].translation() << 0.25, -0.35, 0.19;
	poses[1].translation() << -0.11, 0.13, -0.07;
	// The world origin may be far from the robot. A common right translation
	// preserves the relative constraint but exposes cancellation in float.
	for (auto& pose : poses)
		pose.translate(Eigen::Vector3d(offset, -0.4 * offset, 0));
	const Pose measurement = perturb(0, 0.08) * perturb(2, -0.05) * perturb(3, 0.12) *
		poses[from] * poses[1 - from].inverse();
	const auto expected = reference(poses, from, measurement, mask);
	const auto actual = assemble(poses, from, measurement, mask, deterministic);
	const double errH = (actual.H - expected.H).cwiseAbs().maxCoeff();
	const double errB = (actual.b - expected.b).cwiseAbs().maxCoeff();
	const double tolerance = sizeof(Scalar) == sizeof(float) ? 2e-4 : 1e-7;
	if (actual.H.allFinite() && actual.b.allFinite() && errH < tolerance && errB < tolerance)
		return true;
	std::fprintf(stderr, "offset=%.0f from=%d mask=%#x deterministic=%d max |dH|=%g max |db|=%g\n",
		offset, from, mask, deterministic, errH, errB);
	return false;
}
// At vertical pitch yaw is undefined. Keep both planar translation terms.
bool verifyVertical(bool verticalMeasurement)
{
	const Pose vertical = perturb(1, std::acos(-1.0) / 2);
	const Pose level = perturb(2, 0.6);
	const Poses poses = {verticalMeasurement ? level : vertical, Pose::Identity()};
	Pose measured = verticalMeasurement ? vertical : level;
	measured.translation() << 0.25, -0.5, 0.0;
	const auto expected = reference(poses, 0, measured, 0x18);
	Scalar cost;
	const auto actual = assemble(poses, 0, measured, 0x1c, false, &cost);
	return actual.H.isApprox(expected.H, 1e-5) && actual.b.isApprox(expected.b, 1e-5) &&
		std::abs(cost - 5 * measured.translation().squaredNorm()) < 1e-5;
}
} // namespace

int main()
{
	int failures = 0;
	if (!verifyVertical(false) || !verifyVertical(true))
	{
		std::fprintf(stderr, "Vertical pitch must preserve only the XY residuals.\n");
		++failures;
	}
	for (double offset : {0.0, 40.0})
		for (int from : {0, 1})
			for (int mask : {0x3f, 0x1c, 0x23})
				for (bool deterministic : {false, true})
					failures += !verify(offset, from, mask, deterministic);
	return failures == 0 ? 0 : 1;
}
