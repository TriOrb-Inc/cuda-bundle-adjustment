#include "cuda_bundle_adjustment.h"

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

// Return depth in the nearer camera. Its two-view optimum is 0.20 m
// without a bound, starting from a feasible depth of 0.35 m.
double solve(std::optional<double> minimum = std::nullopt)
{
	cuba::CameraParams camera;
	camera.fx = camera.fy = 100.0;
	camera.cx = camera.cy = 100.0;
	const auto identity = Quaterniond::Identity();
	cuba::PoseVertex anchor(0, identity, Vector3d::Zero(), camera, true);
	cuba::PoseVertex pose(1, identity, Vector3d::Zero(), camera);
	// Keep one pose active for the joint Schur solve. Y cannot change disparity.
	pose.fixedDofMask = 0x3dU;
	cuba::LandmarkVertex point(0, Vector3d(0.55, 0, 0));
	// A fixed point can violate the bound but must never move.
	cuba::LandmarkVertex fixed(1, Vector3d(0, 0, 0.125), true);
	cuba::MonoEdge fixedView({100, 100}, 1.0, &pose, &fixed);
	cuba::MonoEdge farView({120, 100}, 1.0, &pose, &point);
	cuba::MonoEdge nearView({70, 100}, 1.0, &anchor, &point);

	// Both cameras look along body X. For X = 0.40 m the two projections
	// are 100 + 100 * 0.06 / 0.30 and 100 - 100 * 0.06 / 0.20.
	farView.hasExtrinsics = nearView.hasExtrinsics = true;
	farView.q_ext = nearView.q_ext = Quaterniond::FromTwoVectors(Vector3d::UnitX(), Vector3d::UnitZ());
	farView.t_ext = Vector3d(0.06, 0, -0.10);
	nearView.t_ext = Vector3d(-0.06, 0, -0.20);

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
	ba->optimize(15);
	if (fixed.Xw != Vector3d(0, 0, 0.125))
		throw std::runtime_error("fixed landmark moved");
	return (nearView.q_ext * point.Xw + nearView.t_ext).z();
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
		return EXIT_SUCCESS;
	}
	catch (const std::exception& e)
	{
		std::cerr << "Monocular depth test failed: " << e.what() << std::endl;
		return EXIT_FAILURE;
	}
}
