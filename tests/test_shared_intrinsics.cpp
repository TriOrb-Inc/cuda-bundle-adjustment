// SPDX-License-Identifier: Apache-2.0

#include "cuda_bundle_adjustment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
using Eigen::Quaterniond;
using Eigen::Vector3d;
using Calibration = std::array<double, 8>;

constexpr std::array<Calibration, 2> truth_ = {{
	{430, 445, 612, 472, -0.038, 0.006, -0.002, 0.0003},
	{485, 458, 670, 481, -0.063, 0.009, -0.003, 0.0005}
}};

bool active(const int dofs, const size_t index)
{
	if (dofs == 2) return index == 2 || index == 3;
	if (dofs == 3) return index < 4;
	return index < static_cast<size_t>(dofs);
}

cuba::ExtrinsicsVertex makeCamera(const int id, const int dofs)
{
	const double sign = id == 0 ? 1 : -1;
	const Quaterniond q(Eigen::AngleAxisd(0.04 * sign, Vector3d::UnitY()));
	cuba::ExtrinsicsVertex camera(id, q, Vector3d(0.15 * sign, 0, 0), true);
	camera.intrinsicDofs = dofs;
	camera.intrinsics = truth_[id];
	Calibration offset = {7, -6, -8, 11, 0.015, -0.013, 0.007, -0.002};
	if (dofs == 3) offset[1] = offset[0];
	for (size_t i = 0; i < offset.size(); ++i)
	{
		// The fixed control still has a known error to correct if a slot leaks.
		if (dofs == 0 || active(dofs, i))
			camera.intrinsics[i] += sign * offset[i];
	}
	return camera;
}

cuba::PoseVertex makePose(const int id)
{
	const Quaterniond q(Eigen::AngleAxisd(0.015 * id, Vector3d::UnitX()));
	return {id, q, Vector3d(0.13 * id, 0.12 * std::sin(id), 0), {}, id == 0};
}

Vector3d landmark(const int id)
{
	// Sample both the image centre and periphery, at multiple depths.
	const double theta = 0.135 * (id / 24 + 1);
	const double angle = (id % 24) * (std::acos(-1.0) / 12);
	const double r = std::tan(theta);
	return (2.5 + (id % 5) * 0.4) * Vector3d(r * std::cos(angle), r * std::sin(angle), 1);
}

Eigen::Vector2d project(const cuba::PoseVertex& pose, const cuba::ExtrinsicsVertex& camera,
	const Vector3d& point, const Calibration& k)
{
	const Vector3d p = camera.q * (pose.q * point + pose.t) + camera.t;
	const double radius = std::hypot(p.x(), p.y());
	const double theta = std::atan2(radius, p.z());
	const double t = theta * theta;
	const double d = theta * (1 + t * (k[4] + t * (k[5] + t * (k[6] + t * k[7]))));
	return {k[0] * p.x() * d / radius + k[2], k[1] * p.y() * d / radius + k[3]};
}

void verifyCamera(const cuba::ExtrinsicsVertex& camera)
{
	const auto seed = makeCamera(camera.id, camera.intrinsicDofs);
	if (camera.q.coeffs() != seed.q.coeffs() || camera.t != seed.t)
		throw std::runtime_error("camera mounting changed");
	if (camera.intrinsicDofs == 3)
	{
		const auto& k = camera.intrinsics;
		if (std::abs((k[0] - k[1]) - (seed.intrinsics[0] - seed.intrinsics[1])) > 1e-10)
			throw std::runtime_error("shared focal correction changed fx - fy");
	}
	for (size_t i = 0; i < camera.intrinsics.size(); ++i)
	{
		const double value = camera.intrinsics[i];
		const double error = value - truth_[camera.id][i];
		const double tolerance = i < 4 ? 0.05 : 0.0001;
		const bool valid = active(camera.intrinsicDofs, i) ?
			std::abs(error) < tolerance : value == seed.intrinsics[i];
		if (!valid)
			throw std::runtime_error("camera " + std::to_string(camera.id) + " parameter " +
				std::to_string(i) + " error " + std::to_string(error));
	}
}

// Continuing or rebuilding a solved graph must start from the accepted K and
// must not apply its previous correction again at write-back.
void verifyRestart(cuba::CudaBundleAdjustment& ba,
	const std::array<cuba::ExtrinsicsVertex, 2>& cameras)
{
	for (const bool reinitialize : {false, true})
	{
		if (reinitialize)
			ba.initialize();
		ba.optimize(2);
		if (!(ba.initialStatistics().chi2 < ba.nedges() * 0.01 * 0.01))
			throw std::runtime_error("restart used stale camera intrinsics");
		for (const auto& camera : cameras)
			verifyCamera(camera);
	}
}

void verifySolution(const cuba::PoseVertex& anchor, const std::deque<cuba::MonoEdge>& edges,
	const std::array<cuba::ExtrinsicsVertex, 2>& cameras, const int dofs)
{
	if (anchor.t != Vector3d::Zero() || anchor.q.coeffs() != Quaterniond::Identity().coeffs())
		throw std::runtime_error("fixed pose moved");
	double error = 0;
	for (const auto& edge : edges)
	{
		const auto uv = project(*edge.vertexP, *edge.vertexE, edge.vertexL->Xw, edge.vertexE->intrinsics);
		error += (uv - edge.measurement).squaredNorm();
	}
	const double rms = std::sqrt(error / edges.size());
	std::cout << "Final reprojection RMS (px) " << rms << std::endl;
	for (const auto& camera : cameras)
		verifyCamera(camera);
	if (!(dofs == 0 ? rms > 1.0 && std::isfinite(rms) : rms < 0.01))
		throw std::runtime_error("unexpected reprojection error");
}

void run(const int dofs, const bool deterministic)
{
	std::cout << "Shared intrinsics dofs=" << dofs << " deterministic=" << deterministic << std::endl;
	std::array<cuba::ExtrinsicsVertex, 2> cameras{makeCamera(0, dofs), makeCamera(1, dofs)};
	std::deque<cuba::PoseVertex> poses;
	std::deque<cuba::LandmarkVertex> points;
	std::deque<cuba::MonoEdge> edges;
	auto ba = cuba::CudaBundleAdjustment::create();
	for (auto& camera : cameras)
		ba->addExtrinsicsVertex(&camera);
	for (int i = 0; i < 216; ++i)
	{
		points.emplace_back(i, landmark(i), i % 7 != 0);
		if (!points.back().fixed)
			points.back().Xw += Vector3d(0.03, -0.02, 0.02);
		ba->addLandmarkVertex(&points.back());
	}
	for (int i = 0; i < 6; ++i)
	{
		const auto truth = makePose(i);
		auto& pose = poses.emplace_back(truth);
		if (!pose.fixed)
			pose.t += Vector3d(0.02, 0.01, -0.03);
		ba->addPoseVertex(&pose);
		for (auto& point : points)
		{
			// A landmark crosses cameras, but has just one measurement per pose.
			auto& camera = cameras[(point.id + i) % 2];
			const auto uv = project(truth, camera, landmark(point.id), truth_[camera.id]);
			auto& edge = edges.emplace_back(uv, 1.0, &pose, &point);
			edge.vertexE = &camera;
			edge.hasCamera = edge.hasDistortion = true;
			const auto& k = camera.intrinsics;
			edge.camera.fx = k[0];
			edge.camera.fy = k[1];
			edge.camera.cx = k[2];
			edge.camera.cy = k[3];
			std::copy_n(k.begin() + 4, 4, edge.distortion);
			ba->addMonocularEdge(&edge);
		}
	}
	ba->setDeterministicAccum(deterministic);
	ba->initialize();
	ba->optimize(45);
	verifySolution(poses.front(), edges, cameras, dofs);
	if (dofs > 0)
		verifyRestart(*ba, cameras);
	if (dofs == 8)
	{
		std::fill_n(cameras[0].intrinsics.begin() + 4, 4, 0.0);
		try
		{
			ba->initialize();
			throw std::runtime_error("accepted pinhole camera as an 8-parameter fisheye");
		}
		catch (const std::invalid_argument&) {}
	}
}
} // namespace

int main()
{
	try
	{
		for (bool deterministic : {false, true})
			for (int dofs : {0, 2, 3, 4, 8})
				run(dofs, deterministic);
		return EXIT_SUCCESS;
	}
	catch (const std::exception& e)
	{
		std::cerr << "Shared intrinsics test failed: " << e.what() << std::endl;
	}
	catch (...)
	{
		std::cerr << "Shared intrinsics test failed with an unknown exception" << std::endl;
	}
	return EXIT_FAILURE;
}
