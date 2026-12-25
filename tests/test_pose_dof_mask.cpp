// SPDX-License-Identifier: Apache-2.0

#include "cuda_bundle_adjustment.h"

#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
using Coordinates = std::array<double, 6>;
using Eigen::Vector3d;
using cuba::PoseVertex;

// The mask is expressed in world_from_pose coordinates, while CUDA stores pose_from_world.
PoseVertex makePose(const int id, const Coordinates& values, const bool fixed)
{
	const Eigen::Quaterniond worldFromPose =
		Eigen::AngleAxisd(values[5], Vector3d::UnitZ()) *
		Eigen::AngleAxisd(values[4], Vector3d::UnitY()) *
		Eigen::AngleAxisd(values[3], Vector3d::UnitX());
	const auto q = worldFromPose.conjugate();
	cuba::CameraParams camera;
	camera.fx = 440.0;
	camera.fy = 430.0;
	camera.cx = 320.0;
	camera.cy = 240.0;
	return PoseVertex(id, q, q * Vector3d(-values[0], -values[1], -values[2]), camera, fixed);
}

Coordinates coordinates(const PoseVertex& pose)
{
	const auto rotation = pose.q.normalized().conjugate().toRotationMatrix();
	const Vector3d center = -rotation * pose.t;
	return {center.x(), center.y(), center.z(),
		std::atan2(rotation(2, 1), rotation(2, 2)),
		std::atan2(-rotation(2, 0), std::hypot(rotation(2, 1), rotation(2, 2))),
		std::atan2(rotation(1, 0), rotation(0, 0))};
}

Eigen::Vector2d project(const PoseVertex& pose, const Vector3d& point)
{
	const Vector3d p = pose.q * point + pose.t;
	return {pose.camera.fx * p.x() / p.z() + pose.camera.cx,
		pose.camera.fy * p.y() / p.z() + pose.camera.cy};
}

double error(const std::deque<cuba::MonoEdge>& edges)
{
	double sum = 0.0;
	for (const auto& edge : edges)
	{
		const auto prediction = project(*edge.vertexP, edge.vertexL->Xw);
		sum += (prediction - edge.measurement).squaredNorm();
	}
	return sum;
}

// Give the locked components a small nonzero residual as well. An unconstrained
// solve would then change them, even if the free components were solved exactly.
Coordinates observationPose(Coordinates values, const unsigned int mask)
{
	constexpr Coordinates delta = {0.075, -0.061, 0.048, -0.022, 0.018, 0.035};
	for (size_t i = 0; i < values.size(); ++i)
	{
		values[i] += delta[i] * ((mask & (1U << i)) != 0U ? 0.05 : 1.0);
	}
	return values;
}

void verifyPose(const PoseVertex& pose, const Coordinates& initial, const unsigned int mask)
{
	const auto result = coordinates(pose);
	for (size_t i = 0; i < result.size(); ++i)
	{
		const bool locked = (mask & (1U << i)) != 0U;
		const double change = std::abs(result[i] - initial[i]);
		if (!(locked ? change < 2.0e-5 : change > 1.0e-3))
		{
			throw std::runtime_error("pose " + std::to_string(pose.id) +
				" component " + std::to_string(i) + " locked=" + std::to_string(locked) +
				" change=" + std::to_string(change));
		}
	}
}

void verifyGroundTilt(bool deterministic)
{
	auto anchor = makePose(0, {}, true);
	auto pose = makePose(1, {0, 0, 0, 0.03, -0.02, 1.1}, false);
	cuba::RelativePoseEdge ground(&anchor, &pose, Eigen::Quaterniond::Identity(),
		Vector3d::Zero(), 1e6, 8e6, 0x23);
	cuba::LandmarkVertex point(0, Vector3d(0, 0, 5), true);
	cuba::MonoEdge observation(project(pose, point.Xw), 1.0, &pose, &point);
	auto ba = cuba::CudaBundleAdjustment::create();
	ba->addPoseVertex(&anchor);
	ba->addPoseVertex(&pose);
	ba->addLandmarkVertex(&point);
	ba->addMonocularEdge(&observation);
	ba->addRelativePoseEdge(&ground);
	ba->setDeterministicAccum(deterministic);
	ba->initialize();
	ba->optimize(1);
	const auto result = coordinates(pose);
	if (!(std::hypot(result[3], result[4]) < 0.003))
		throw std::runtime_error("ground prior failed to reduce roll and pitch at nonzero yaw");
}

void run(const bool joint, const unsigned int mask, const bool deterministic)
{
	std::cout << "CUDA pose masks, " << (joint ? "joint Schur" : "pose only")
		<< ", mask=" << mask << std::endl;
	constexpr std::array<Coordinates, 6> seeds = {{
		{-0.8, 0.0, 0.0, 0.0, 0.0, 0.0},
		{ 0.9, 0.0, 0.0, 0.0, 0.0, 0.0},
		{ 0.1, -0.2, 0.0, 0.0, 0.0, 0.26},
		{-0.3, 0.2, 0.15, 0.10, -0.08, -0.27},
		{ 0.4, 0.1, -0.12, -0.07, 0.13, 0.32},
		{ 0.2, -0.1, 0.16, 0.03, -0.09, 0.12},
	}};
	// Two fixed anchors, planar, fixed X/pitch/yaw, arbitrary mask, unrestricted.
	const std::array<unsigned int, 6> masks = {0U, 0U, 0x1cU, 0x31U, mask, 0U};
	std::deque<PoseVertex> poses;
	std::deque<cuba::LandmarkVertex> points;
	std::deque<cuba::MonoEdge> edges;
	auto ba = cuba::CudaBundleAdjustment::create();
	for (int i = 0; i < 60; ++i)
	{
		const Vector3d point((i % 10 - 4.5) * 0.30, (i / 10 - 2.5) * 0.37, 4.0 + i % 7 * 0.45);
		points.emplace_back(i, point, !joint);
		ba->addLandmarkVertex(&points.back());
	}
	for (size_t i = 0; i < seeds.size(); ++i)
	{
		const bool anchor = i < 2;
		const int id = static_cast<int>(i);
		poses.push_back(makePose(id, seeds[i], anchor));
		auto& pose = poses.back();
		pose.fixedDofMask = masks[i];
		ba->addPoseVertex(&pose);
		const auto truth = makePose(id, anchor ? seeds[i] : observationPose(seeds[i], masks[i]), anchor);
		for (auto& point : points)
		{
			edges.emplace_back(project(truth, point.Xw), 1.0, &pose, &point);
			ba->addMonocularEdge(&edges.back());
		}
	}
	const double initial = error(edges);
	ba->setDeterministicAccum(deterministic);
	ba->initialize();
	ba->optimize(15);
	const auto& before = ba->initialStatistics();
	if (before.iteration != -1 || std::abs(before.chi2 - initial) > 1e-4 * initial ||
		before.visualChi2 != before.chi2 || before.relativePoseChi2 != 0.0)
		throw std::runtime_error("initial statistics do not match the input projections");
	const double final = error(edges);
	std::cout << "Squared reprojection error " << initial << " -> " << final << std::endl;
	if (!(initial > 0.0 && final < 0.1 * initial))
		throw std::runtime_error("insufficient reprojection improvement");
	for (size_t i = 0; i < poses.size(); ++i)
		verifyPose(poses[i], seeds[i], i < 2 ? 0x3fU : masks[i]);
}
} // namespace

int main()
{
	try
	{
		verifyGroundTilt(false);
		verifyGroundTilt(true);
		for (unsigned int mask = 0; mask <= 0x3fU; ++mask)
		{
			run(false, mask, false);
			run(true, mask, false);
			run(false, mask, true);
			run(true, mask, true);
		}
		return EXIT_SUCCESS;
	}
	catch (const std::exception& e)
	{
		std::cerr << "CUDA pose mask test failed: " << e.what() << std::endl;
	}
	catch (...)
	{
		std::cerr << "CUDA pose mask test failed with an unknown exception" << std::endl;
	}
	return EXIT_FAILURE;
}
