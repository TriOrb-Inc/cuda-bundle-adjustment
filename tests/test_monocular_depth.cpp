#include "cuda_bundle_adjustment.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

namespace
{
using Eigen::Quaterniond;
using Eigen::Vector3d;

// Invalid bounds must fail at configuration time, before a solve can start.
void checkInvalidBounds()
{
	auto ba = cuba::CudaBundleAdjustment::create();
	for (double bound : {-1.0, std::numeric_limits<double>::infinity(),
		std::numeric_limits<double>::quiet_NaN()})
	{
		try
		{
			ba->setMinimumMonocularDepth(bound);
		}
		catch (const std::invalid_argument&)
		{
			continue;
		}
		throw std::runtime_error("accepted invalid minimum monocular depth");
	}
}

// Return the smaller of the two depths. The parallel pair can target any positive depth.
double solve(std::optional<double> minimum = std::nullopt, bool oblique = false, double target = 0.20)
{
	cuba::CameraParams camera;
	camera.fx = camera.fy = 100.0;
	camera.cx = camera.cy = 100.0;
	const auto identity = Quaterniond::Identity();
	const Vector3d offset(-0.125, 0, 0);
	cuba::PoseVertex anchor(0, identity, offset, camera, true);
	cuba::PoseVertex pose(1, identity, offset, camera);
	// Keep one pose active for the joint Schur solve. Y cannot change disparity.
	pose.fixedDofMask = 0x3dU;
	cuba::LandmarkVertex point(0, Vector3d(0.55, 0, 0) - offset);
	// A fixed point can violate the bound but must never move.
	const Vector3d fixedPosition = Vector3d(0, 0, 0.125) - offset;
	cuba::LandmarkVertex fixed(1, fixedPosition, true);
	cuba::MonoEdge fixedView({100, 100}, 1.0, &pose, &fixed);
	// The parallel cameras are 0.10 m apart along body X and offset by ±0.06 m laterally.
	cuba::MonoEdge farView({100 + 6 / (target + 0.10), 100}, 1.0, &pose, &point);
	cuba::MonoEdge nearView({100 - 6 / target, 100}, 1.0, &anchor, &point);

	farView.hasExtrinsics = nearView.hasExtrinsics = true;
	farView.q_ext = nearView.q_ext = Quaterniond::FromTwoVectors(Vector3d::UnitX(), Vector3d::UnitZ());
	farView.t_ext = Vector3d(0.06, 0, -0.10);
	nearView.t_ext = Vector3d(-0.06, 0, -0.20);

	if (oblique)
	{
		// Both optical axes intersect at body X = 0.40 m, depth 0.20 m.
		// The feasible seed has depth 0.32 m in both views.
		const Eigen::AngleAxisd tilt(std::atan2(0.6, 0.8), Vector3d::UnitY());
		farView.q_ext = tilt * farView.q_ext;
		nearView.q_ext = tilt.inverse() * nearView.q_ext;
		farView.t_ext = Vector3d(-0.24, 0, -0.12);
		nearView.t_ext = Vector3d(0.24, 0, -0.12);
		farView.measurement[0] = nearView.measurement[0] = 100;
	}

	auto ba = cuba::CudaBundleAdjustment::create();
	ba->addPoseVertex(&anchor);
	ba->addPoseVertex(&pose);
	ba->addLandmarkVertex(&point);
	ba->addLandmarkVertex(&fixed);
	ba->addMonocularEdge(&fixedView);
	ba->addMonocularEdge(&farView);
	ba->addMonocularEdge(&nearView);
	if (minimum)
		ba->setMinimumMonocularDepth(*minimum);
	ba->initialize();
	ba->optimize(oblique ? 1 : 15);
	if (fixed.Xw != fixedPosition)
		throw std::runtime_error("fixed landmark moved");
	const auto depth = [&point](const cuba::MonoEdge& edge) {
		const auto& body = *edge.poseVertex();
		return (edge.q_ext * (body.q * point.Xw + body.t) + edge.t_ext).z();
	};
	const double a = depth(nearView);
	const double b = depth(farView);
	if (!std::isfinite(a) || !std::isfinite(b))
		throw std::runtime_error("non-finite camera depth");
	if (oblique)
		std::cout << "Depths after one step (m): " << a << ", " << b << std::endl;
	return std::min(a, b);
}
} // namespace

// Check that the bound takes effect without freezing the landmark at its seed.
int main()
{
	try
	{
		checkInvalidBounds();
		const double unbounded = solve(0.0);
		if (std::abs(solve() - unbounded) > 1e-5 || std::abs(solve(0.10) - unbounded) > 1e-5)
			throw std::runtime_error("an inactive bound changed the optimum");
		const double bounded = solve(0.30);
		std::cout << "Depth in nearer view (m): unbounded=" << unbounded
			<< ", bounded=" << bounded << std::endl;
		if (!(std::abs(unbounded - 0.20) < 1e-4 && bounded >= 0.30 && bounded < 0.3001))
			throw std::runtime_error("unexpected optimized camera depth");

		// A valid near-field optimum must survive the lower tracking bound.
		const double target = 0.275;
		if (std::abs(solve(0.25, false, target) - target) > 1e-4 || solve(0.30, false, target) < 0.30)
			throw std::runtime_error("the configured depth did not distinguish a near-field point");

		// Correcting just the most violated view leaves the other below the limit.
		const double depth = solve(0.30, true);
		if (!(depth >= 0.30 && depth < 0.3001))
			throw std::runtime_error("unexpected depth in oblique camera pair");
		return EXIT_SUCCESS;
	}
	catch (const std::exception& e)
	{
		std::cerr << "Monocular depth test failed: " << e.what() << std::endl;
		return EXIT_FAILURE;
	}
}
