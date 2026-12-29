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

struct Result
{
	double z;
	Vector3d point;
	double initial;
	cuba::BatchStatistics stats;
};

// A fixed point drives the body from Z=0 to -2 m. A second point observed
// from that body and a second view must also roll back on a rejected trial.
Result solve(int iterations, std::optional<double> limit = std::nullopt, double targetX = 25)
{
	cuba::CameraParams camera;
	camera.fx = camera.fy = 100;
	const auto identity = Quaterniond::Identity();
	cuba::PoseVertex moving(0, identity, Vector3d::Zero(), camera);
	cuba::PoseVertex anchor(1, identity, Vector3d(1, 0, 0), camera, true);
	cuba::PoseVertex still(2, identity, Vector3d::Zero(), camera);
	// Only Z is free. The stationary body must not dilute the moving mean.
	moving.fixedDofMask = still.fixedDofMask = 0x3bU;
	cuba::LandmarkVertex fixed(0, Vector3d(1, 0, 2), true);
	cuba::LandmarkVertex point(1, Vector3d(0, 0, 2));
	cuba::MonoEdge target({targetX, 0}, 1, &moving, &fixed);
	cuba::MonoEdge stationary({50, 0}, 1, &still, &fixed);
	cuba::MonoEdge first({0, 0}, 1, &moving, &point);
	cuba::MonoEdge second({100.0 / 3, 0}, 1, &anchor, &point);

	auto ba = cuba::CudaBundleAdjustment::create();
	for (auto* pose : {&moving, &anchor, &still})
		ba->addPoseVertex(pose);
	ba->addLandmarkVertex(&fixed);
	ba->addLandmarkVertex(&point);
	for (auto* edge : {&target, &stationary, &first, &second})
		ba->addMonocularEdge(edge);
	if (limit)
		ba->setMaxMeanPoseDisplacement(*limit);
	ba->initialize();
	ba->optimize(iterations);
	return {-moving.t.z(), point.Xw, ba->initialStatistics().chi2, ba->batchStatistics()};
}

// Compare a guarded run with an independently truncated unguarded solve.
void verifyRollback()
{
	const auto first = solve(1);
	const auto stopped = solve(10, 1.3);
	if (!(first.z < -0.95 && first.z > -1.05 && stopped.stats.size() == 2 &&
		std::abs(stopped.z - first.z) < 1e-5 && (stopped.point - first.point).norm() < 1e-5))
		throw std::runtime_error("did not restore the last safe pose and landmark");
	const auto& last = stopped.stats.back();
	if (!(last.iteration == 1 && last.chi2 == stopped.stats.front().chi2 &&
		last.visualChi2 == last.chi2 && last.relativePoseChi2 == 0 && last.chi2 < stopped.initial))
		throw std::runtime_error("reported a rejected objective");
}

// The first trial moves almost 1 m. Retry the same graph until a
// smaller step fits, or restore the input if even the last trial is too big.
void verifyFirstStep()
{
	const auto retry = solve(1, 0.5);
	if (!(retry.z >= -0.5 && retry.z < -1e-3 && retry.point.z() > 2 &&
		retry.stats.size() == 1 && retry.stats.front().chi2 < retry.initial))
		throw std::runtime_error("failed to accept a damped first step");

	// This large image outlier keeps every step above the stationary tolerance.
	const auto blocked = solve(10, 1e-9, -950);
	if (!(blocked.z == 0 && blocked.point == Vector3d(0, 0, 2) &&
		blocked.stats.size() == 1 && blocked.stats.front().chi2 == blocked.initial))
		throw std::runtime_error("failed to restore the initial state after retries");
}

// With one turn and one 1 m translation, the mean is 0.5 m. Moving the
// pivot away from the origin also detects comparisons of t instead of -R' t.
void verifyTurnInPlace(double pivot)
{
	cuba::CameraParams camera;
	camera.fx = camera.fy = 100;
	cuba::PoseVertex pose(0, Quaterniond::Identity(), Vector3d(-pivot, 0, 0), camera);
	cuba::PoseVertex moving(1, Quaterniond::Identity(), Vector3d(-pivot, 0, 0), camera);
	pose.fixedDofMask = 0x1fU;
	moving.fixedDofMask = 0x3bU;
	cuba::LandmarkVertex point(0, Vector3d(pivot + 1, 0, 2), true);
	cuba::MonoEdge view({50 * std::cos(0.4), -50 * std::sin(0.4)}, 1, &pose, &point);
	cuba::MonoEdge target({25, 0}, 1, &moving, &point);
	auto ba = cuba::CudaBundleAdjustment::create();
	ba->addPoseVertex(&pose);
	ba->addPoseVertex(&moving);
	ba->addLandmarkVertex(&point);
	ba->addMonocularEdge(&view);
	ba->addMonocularEdge(&target);
	ba->setMaxMeanPoseDisplacement(0.60);
	ba->initialize();
	ba->optimize(1);
	if (!(moving.t.z() > 0.95 && pose.q.angularDistance(Quaterniond::Identity()) > 0.35))
		throw std::runtime_error("rotation in place triggered displacement guard");
}

// Negative and nonfinite limits are invalid even when no graph is attached.
void verifyConfiguration()
{
	auto ba = cuba::CudaBundleAdjustment::create();
	for (double limit : {-1.0, std::numeric_limits<double>::infinity(),
		std::numeric_limits<double>::quiet_NaN()})
	{
		try
		{
			ba->setMaxMeanPoseDisplacement(limit);
		}
		catch (const std::invalid_argument&)
		{
			continue;
		}
		throw std::runtime_error("accepted invalid displacement limit");
	}
	const auto baseline = solve(10);
	const auto disabled = solve(10, 0.0);
	if (!(std::abs(baseline.z + 2) < 1e-4 && std::abs(baseline.z - disabled.z) < 1e-5 &&
		std::abs(disabled.point.z() - 3) < 1e-4))
		throw std::runtime_error("disabled limit altered convergence");
}
} // namespace

int main()
{
	try
	{
		verifyConfiguration();
		verifyRollback();
		verifyFirstStep();
		verifyTurnInPlace(0);
		verifyTurnInPlace(5);
		return EXIT_SUCCESS;
	}
	catch (const std::exception& e)
	{
		std::cerr << "Pose displacement test failed: " << e.what() << std::endl;
		return EXIT_FAILURE;
	}
}
