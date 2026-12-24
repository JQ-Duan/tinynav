#include "frontend/sensors/data_preparer.hpp"
#include "frontend/sensors/frame_assembler.hpp"
#include "frontend/sensors/imu_buffer.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace tinynav::frontend;
using Image = sensor_msgs::msg::Image;
using Imu = sensor_msgs::msg::Imu;
using CameraInfo = sensor_msgs::msg::CameraInfo;

void require(bool passed, const char* expression, int line) {
    if (!passed) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}

#define CHECK(expression) require(static_cast<bool>(expression), #expression, __LINE__)

bool near(double left, double right, double tolerance = 1e-5) {
    return std::abs(left - right) <= tolerance;
}

builtin_interfaces::msg::Time stamp(TimestampNs ns) {
    builtin_interfaces::msg::Time result;
    auto seconds = ns / 1'000'000'000;
    auto remainder = ns % 1'000'000'000;
    if (remainder < 0) {
        --seconds;
        remainder += 1'000'000'000;
    }
    result.sec = static_cast<std::int32_t>(seconds);
    result.nanosec = static_cast<std::uint32_t>(remainder);
    return result;
}

std::shared_ptr<Imu> imu(TimestampNs ns) {
    auto message = std::make_shared<Imu>();
    message->header.stamp = stamp(ns);
    message->header.frame_id = "imu";
    message->orientation_covariance[0] = -1.0;
    message->linear_acceleration.x = 0.25;
    message->linear_acceleration.y = -0.5;
    message->linear_acceleration.z = 9.81;
    message->angular_velocity.x = 0.1;
    message->angular_velocity.y = 0.2;
    message->angular_velocity.z = -0.3;
    return message;
}

void fill(ImuBuffer& buffer, std::initializer_list<TimestampNs> values) {
    for (auto value : values) {
        CHECK(buffer.push(imu(value)) == ImuPushStatus::Accepted);
    }
}

void expect_samples(const ImuReadResult& result,
                    std::initializer_list<TimestampNs> values) {
    CHECK(result.status == ImuReadStatus::Ready);
    CHECK(result.interval.samples.size() == values.size());
    auto expected = values.begin();
    for (const auto& sample : result.interval.samples) {
        CHECK(sensor_timestamp_ns(sample->header.stamp) == *expected++);
    }
}

std::shared_ptr<Image> gray(TimestampNs ns, const std::string& frame = "left") {
    auto image = std::make_shared<Image>();
    image->header.stamp = stamp(ns);
    image->header.frame_id = frame;
    image->width = 2;
    image->height = 2;
    image->encoding = "mono8";
    image->step = 4;
    image->data = {10, 20, 0xab, 0xab, 30, 40, 0xab, 0xab};
    return image;
}

void encode_u32(std::uint8_t* destination, std::uint32_t bits, bool big_endian) {
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned shift = (big_endian ? 3 - i : i) * 8;
        destination[i] = static_cast<std::uint8_t>(bits >> shift);
    }
}

std::shared_ptr<Image> depth(TimestampNs ns, bool big_endian = false) {
    auto image = gray(ns, "depth");
    image->encoding = "32FC1";
    image->is_bigendian = big_endian;
    image->step = 12;
    image->data.assign(image->step * image->height, 0xab);
    const float values[4] = {2.5F, -1.0F, std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity()};
    for (unsigned index = 0; index < 4; ++index) {
        std::uint32_t bits;
        std::memcpy(&bits, &values[index], sizeof(bits));
        const auto offset = (index / 2) * image->step + (index % 2) * 4;
        encode_u32(image->data.data() + offset, bits, big_endian);
    }
    return image;
}

std::shared_ptr<Image> integer_depth(TimestampNs ns, bool big_endian) {
    auto image = gray(ns, "depth");
    image->encoding = "16UC1";
    image->is_bigendian = big_endian;
    image->step = 6;
    image->data.assign(image->step * image->height, 0xab);
    const std::uint16_t values[4] = {1000, 0, 2500, 65535};
    for (unsigned index = 0; index < 4; ++index) {
        const auto offset = (index / 2) * image->step + (index % 2) * 2;
        image->data[offset] = static_cast<std::uint8_t>(values[index] >> (big_endian ? 8 : 0));
        image->data[offset + 1] = static_cast<std::uint8_t>(values[index] >> (big_endian ? 0 : 8));
    }
    return image;
}

CameraInfo camera_info(bool right) {
    CameraInfo info;
    info.header.frame_id = right ? "right" : "left";
    info.width = 2;
    info.height = 2;
    info.k = {100, 0, 0.5, 0, 100, 0.5, 0, 0, 1};
    info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    info.p = {100, 0, 0.5, right ? -10.0 : 0.0,
              0, 100, 0.5, 0, 0, 0, 1, 0};
    return info;
}

void calibrate(DataPreparer& preparer) {
    CHECK(preparer.set_calibration(camera_info(false), camera_info(true)) ==
          PreparationStatus::Ready);
}

void enqueue(FrameAssembler& assembler, TimestampNs ns) {
    CHECK(assembler.push_left(gray(ns)) == FramePushStatus::Accepted);
    CHECK(assembler.push_right(gray(ns, "right")) == FramePushStatus::Accepted);
    CHECK(assembler.push_depth(depth(ns)) == FramePushStatus::Accepted);
}

SynchronizedFrame raw_frame() {
    SynchronizedFrame frame;
    frame.id = 1;
    frame.timestamp_ns = 20;
    frame.first_frame = false;
    frame.left = gray(20);
    frame.right = gray(20, "right");
    frame.depth = depth(20);
    frame.imu.start_ns = 10;
    frame.imu.end_ns = 20;
    frame.imu.samples = {imu(5), imu(15), imu(25)};
    return frame;
}

void test_imu_boundaries_and_validation() {
    CHECK(sensor_timestamp_ns(stamp(-1)) == -1);
    auto invalid_stamp = stamp(0);
    invalid_stamp.nanosec = 1'000'000'000;
    bool rejected_stamp = false;
    try {
        (void)sensor_timestamp_ns(invalid_stamp);
    } catch (const std::invalid_argument&) {
        rejected_stamp = true;
    }
    CHECK(rejected_stamp);

    ImuBuffer buffer;
    CHECK(buffer.read_interval(0, 10).status == ImuReadStatus::Empty);
    fill(buffer, {0, 10, 20, 30});
    expect_samples(buffer.read_interval(10, 20), {10, 20});
    expect_samples(buffer.read_interval(5, 25), {0, 10, 20, 30});
    expect_samples(buffer.read_interval(12, 18), {10, 20});
    expect_samples(buffer.read_interval(20, 20), {20});
    expect_samples(buffer.read_interval(25, 25), {20, 30});
    // Independent consumers may reread ranges after another consumer advances.
    expect_samples(buffer.read_interval(20, 30), {20, 30});
    expect_samples(buffer.read_interval(5, 25), {0, 10, 20, 30});
    CHECK(buffer.size() == 4);
    CHECK(buffer.read_interval(-1, 10).status == ImuReadStatus::HistoryUnavailable);
    CHECK(buffer.read_interval(20, 31).status == ImuReadStatus::AwaitingData);
    CHECK(buffer.read_interval(20, 10).status == ImuReadStatus::InvalidInterval);
    CHECK(buffer.push(imu(30)) == ImuPushStatus::DuplicateTimestamp);
    CHECK(buffer.push(imu(25)) == ImuPushStatus::OutOfOrder);
    CHECK(buffer.push(nullptr) == ImuPushStatus::InvalidSample);
    auto invalid = imu(40);
    invalid->linear_acceleration_covariance[0] = -1;
    CHECK(buffer.push(invalid) == ImuPushStatus::InvalidSample);
    invalid = imu(40);
    invalid->angular_velocity.z = std::numeric_limits<double>::infinity();
    CHECK(buffer.push(invalid) == ImuPushStatus::InvalidSample);
    CHECK(buffer.latest_timestamp() == 30);
    CHECK(buffer.statistics().rejected == 5);
}

void test_imu_retention_and_lifetime() {
    ImuBuffer limited(ImuBufferConfig{3, std::nullopt, std::nullopt});
    fill(limited, {0, 10, 20});
    const auto snapshot = limited.read_interval(0, 20);
    CHECK(limited.push(imu(30)) == ImuPushStatus::AcceptedWithEviction);
    CHECK(limited.oldest_timestamp() == 10);
    CHECK(limited.read_interval(0, 30).status == ImuReadStatus::HistoryUnavailable);
    limited.clear();
    CHECK(limited.size() == 0);
    CHECK(limited.statistics().received == 0);
    CHECK(sensor_timestamp_ns(snapshot.interval.samples.front()->header.stamp) == 0);

    ImuBuffer timed(ImuBufferConfig{20, TimestampNs{15}, std::nullopt});
    fill(timed, {0, 10, 20});
    CHECK(timed.push(imu(30)) == ImuPushStatus::AcceptedWithEviction);
    CHECK(timed.oldest_timestamp() == 10);  // Boundary immediately before cutoff 15.
    expect_samples(timed.read_interval(15, 30), {10, 20, 30});
    CHECK(timed.push(imu(40)) == ImuPushStatus::AcceptedWithEviction);
    CHECK(timed.oldest_timestamp() == 20);

    ImuBuffer unrestricted;
    fill(unrestricted, {0, 1000});
    expect_samples(unrestricted.read_interval(10, 20), {0, 1000});
    ImuBuffer restricted(ImuBufferConfig{10, std::nullopt, TimestampNs{10}});
    fill(restricted, {0, 10, 30});
    expect_samples(restricted.read_interval(0, 10), {0, 10});
    CHECK(restricted.read_interval(15, 20).status == ImuReadStatus::GapTooLarge);
}

void test_concurrent_imu_snapshots() {
    constexpr TimestampNs last = 500;
    ImuBuffer buffer(ImuBufferConfig{501, std::nullopt, std::nullopt});
    std::atomic<bool> done{false};
    std::atomic<bool> good{true};
    std::thread reader([&] {
        std::size_t reads = 0;
        while (!done.load() || reads < 25) {
            const auto latest = buffer.latest_timestamp();
            if (!latest) {
                std::this_thread::yield();
                continue;
            }
            const auto result = buffer.read_interval(0, *latest);
            if (result.status != ImuReadStatus::Ready || result.interval.samples.empty() ||
                sensor_timestamp_ns(result.interval.samples.front()->header.stamp) != 0 ||
                sensor_timestamp_ns(result.interval.samples.back()->header.stamp) != *latest) {
                good = false;
            }
            ++reads;
        }
    });
    for (TimestampNs ns = 0; ns <= last; ++ns) {
        if (buffer.push(imu(ns)) != ImuPushStatus::Accepted) {
            good = false;
        }
    }
    done = true;
    reader.join();
    CHECK(good.load());
}

void test_frame_delivery_and_delayed_imu() {
    ImuBuffer buffer;
    FrameAssembler assembler(buffer);
    enqueue(assembler, 10);
    CHECK(assembler.peek_frame().status == FrameAssemblyStatus::WaitingForImu);
    fill(buffer, {0, 10});
    auto first = assembler.peek_frame();
    CHECK(first.status == FrameAssemblyStatus::Ready);
    CHECK(first.frame);
    CHECK(first.frame->first_frame);
    CHECK(first.frame->imu.start_ns == 10);
    CHECK(first.frame->imu.end_ns == 10);
    CHECK(assembler.peek_frame().frame->id == first.frame->id);
    CHECK(!assembler.commit_frame(first.frame->id + 1));
    enqueue(assembler, 20);
    CHECK(assembler.peek_frame().frame->id == first.frame->id);
    CHECK(assembler.commit_frame(first.frame->id));
    CHECK(!assembler.commit_frame(first.frame->id));
    CHECK(assembler.peek_frame().status == FrameAssemblyStatus::WaitingForImu);
    fill(buffer, {15, 25});
    const auto second = assembler.peek_frame();
    CHECK(second.status == FrameAssemblyStatus::Ready);
    CHECK(second.frame->imu.start_ns == 10);
    CHECK(second.frame->imu.end_ns == 20);
    CHECK(assembler.discard_frame(second.frame->id));
    fill(buffer, {35});
    enqueue(assembler, 30);
    const auto third = assembler.peek_frame();
    CHECK(third.status == FrameAssemblyStatus::Ready);
    CHECK(third.frame->imu.start_ns == 10);  // Discard did not advance the anchor.
    CHECK(third.frame->imu.end_ns == 30);
    CHECK(assembler.commit_frame(third.frame->id));
    CHECK(assembler.statistics().committed_frames == 2);
    CHECK(assembler.statistics().discarded_frames == 1);

    assembler.reset();
    enqueue(assembler, 10);
    const auto replayed = assembler.peek_frame();
    CHECK(replayed.status == FrameAssemblyStatus::Ready);
    CHECK(replayed.frame->first_frame);
    CHECK(replayed.frame->id != first.frame->id);
    CHECK(!assembler.commit_frame(first.frame->id));
    CHECK(assembler.commit_frame(replayed.frame->id));
}

void test_frame_matching_and_history_errors() {
    ImuBuffer buffer;
    fill(buffer, {0, 10, 20, 30, 40});
    FrameAssembler exact(buffer);
    exact.reset(0);
    CHECK(exact.push_left(gray(10)) == FramePushStatus::Accepted);
    CHECK(exact.push_right(gray(11, "right")) == FramePushStatus::Accepted);
    CHECK(exact.push_depth(depth(10)) == FramePushStatus::Accepted);
    CHECK(exact.peek_frame().status == FrameAssemblyStatus::WaitingForImages);
    enqueue(exact, 20);
    const auto next = exact.peek_frame();
    CHECK(next.status == FrameAssemblyStatus::Ready);
    CHECK(next.frame->imu.start_ns == 0);
    CHECK(next.frame->imu.end_ns == 20);
    CHECK(exact.statistics().unmatched_images > 0);

    FrameAssembler tolerant(buffer, FrameAssemblerConfig{10, 2});
    CHECK(tolerant.push_left(gray(20)) == FramePushStatus::Accepted);
    CHECK(tolerant.push_right(gray(21, "right")) == FramePushStatus::Accepted);
    CHECK(tolerant.push_depth(depth(18)) == FramePushStatus::Accepted);
    const auto near_frame = tolerant.peek_frame();
    CHECK(near_frame.status == FrameAssemblyStatus::Ready);
    CHECK(sensor_timestamp_ns(near_frame.frame->right->header.stamp) == 21);
    CHECK(sensor_timestamp_ns(near_frame.frame->depth->header.stamp) == 18);
    CHECK(near_frame.frame->timestamp_ns == 20);
    DataPreparer preparer;
    calibrate(preparer);
    const auto prepared_near = preparer.prepare(*near_frame.frame);
    CHECK(prepared_near.status == PreparationStatus::Ready);
    CHECK(prepared_near.frame->timestamp_ns == 20);
    CHECK(prepared_near.frame->right_timestamp_ns == 21);
    CHECK(prepared_near.frame->depth_timestamp_ns == 18);

    FrameAssembler bounded(buffer, FrameAssemblerConfig{1, 0});
    CHECK(bounded.push_left(gray(10)) == FramePushStatus::Accepted);
    CHECK(bounded.push_left(gray(20)) == FramePushStatus::AcceptedWithEviction);
    CHECK(bounded.push_left(gray(20)) == FramePushStatus::DuplicateTimestamp);
    CHECK(bounded.push_left(gray(19)) == FramePushStatus::OutOfOrder);
    CHECK(bounded.push_right(nullptr) == FramePushStatus::InvalidMessage);
    CHECK(bounded.push_right(gray(20, "right")) == FramePushStatus::Accepted);
    CHECK(bounded.push_depth(depth(20)) == FramePushStatus::Accepted);
    CHECK(bounded.peek_frame().status == FrameAssemblyStatus::Ready);
    CHECK(bounded.statistics().evicted_images == 1);

    ImuBuffer small(ImuBufferConfig{2, std::nullopt, std::nullopt});
    fill(small, {10, 20});
    FrameAssembler lost(small);
    lost.reset(0);
    enqueue(lost, 20);
    CHECK(lost.peek_frame().status == FrameAssemblyStatus::ImuHistoryUnavailable);
    CHECK(lost.peek_frame().status == FrameAssemblyStatus::ImuHistoryUnavailable);
    lost.reset(10);
    enqueue(lost, 20);
    CHECK(lost.peek_frame().status == FrameAssemblyStatus::Ready);
}

void test_calibration_and_prepared_data() {
    DataPreparer preparer;
    auto raw = raw_frame();
    CHECK(preparer.prepare(raw).status == PreparationStatus::CalibrationMissing);
    calibrate(preparer);
    auto result = preparer.prepare(raw);
    CHECK(result.status == PreparationStatus::Ready);
    CHECK(result.frame);
    CHECK(result.frame->left_gray.type() == CV_8UC1);
    CHECK(result.frame->left_gray.at<std::uint8_t>(0, 0) == 10);
    CHECK(result.frame->left_gray.at<std::uint8_t>(1, 1) == 40);
    CHECK(result.frame->depth_meters.type() == CV_32FC1);
    CHECK(near(result.frame->depth_meters.at<float>(0, 0), 2.5));
    CHECK(result.frame->depth_valid_mask.at<std::uint8_t>(0, 0) == 255);
    CHECK(std::isnan(result.frame->depth_meters.at<float>(0, 1)));
    CHECK(std::isnan(result.frame->depth_meters.at<float>(1, 0)));
    CHECK(std::isnan(result.frame->depth_meters.at<float>(1, 1)));
    CHECK(result.frame->depth_valid_mask.at<std::uint8_t>(1, 1) == 0);
    CHECK(near(result.frame->calibration.baseline_m, 0.1));
    CHECK(result.frame->imu.size() == 3);
    CHECK(result.frame->imu.front().timestamp_ns == 5);
    CHECK(result.frame->imu_frame_id == "imu");
    CHECK(near(result.frame->imu.front().acceleration_mps2[2], 9.81));
    CHECK(near(result.frame->imu.front().angular_velocity_radps[2], -0.3));
    CHECK(result.frame->imu_start_ns == 10);
    CHECK(result.frame->imu_end_ns == 20);
    CHECK(result.frame->timestamp_ns == 20);
    CHECK(result.frame->id == raw.id);
    CHECK(result.frame->left_gray.u != nullptr);
    CHECK(result.frame->depth_meters.u != nullptr);
    raw = {};
    CHECK(result.frame->left_gray.at<std::uint8_t>(1, 0) == 30);
    CHECK(near(result.frame->depth_meters.at<float>(0, 0), 2.5));

    auto invalid = camera_info(true);
    invalid.k[0] = 0;
    CHECK(preparer.set_calibration(camera_info(false), invalid) ==
          PreparationStatus::InvalidCalibration);
    CHECK(preparer.prepare(raw_frame()).status == PreparationStatus::CalibrationMissing);
    calibrate(preparer);
    preparer.clear_calibration();
    CHECK(preparer.prepare(raw_frame()).status == PreparationStatus::CalibrationMissing);
}

void test_color_conversion_and_padding() {
    DataPreparer preparer;
    calibrate(preparer);
    for (const std::string encoding : {"rgb8", "bgr8", "rgba8", "bgra8"}) {
        const bool blue_first = encoding[0] == 'b';
        const unsigned channels = encoding.size() == 5 ? 4 : 3;
        auto color = gray(20);
        color->encoding = encoding;
        color->step = 2 * channels + 3;
        color->data.assign(color->step * color->height, 0xab);
        const std::uint8_t rgb[4][3] = {{255, 0, 0}, {0, 255, 0},
                                      {0, 0, 255}, {255, 255, 255}};
        for (unsigned index = 0; index < 4; ++index) {
            const auto offset = (index / 2) * color->step + (index % 2) * channels;
            color->data[offset] = rgb[index][blue_first ? 2 : 0];
            color->data[offset + 1] = rgb[index][1];
            color->data[offset + 2] = rgb[index][blue_first ? 0 : 2];
            if (channels == 4) {
                color->data[offset + 3] = 17;
            }
        }
        auto raw = raw_frame();
        raw.left = color;
        const auto prepared = preparer.prepare(raw);
        CHECK(prepared.status == PreparationStatus::Ready);
        const auto& matrix = prepared.frame->left_gray;
        CHECK(matrix.at<std::uint8_t>(0, 0) == 76);
        CHECK(matrix.at<std::uint8_t>(0, 1) == 150);
        CHECK(matrix.at<std::uint8_t>(1, 0) == 29);
        CHECK(matrix.at<std::uint8_t>(1, 1) == 255);
    }
}

void test_depth_byte_order_and_scale() {
    DataPreparer floats;
    calibrate(floats);
    for (bool big : {false, true}) {
        auto raw = raw_frame();
        raw.depth = depth(20, big);
        const auto result = floats.prepare(raw);
        CHECK(result.status == PreparationStatus::Ready);
        CHECK(near(result.frame->depth_meters.at<float>(0, 0), 2.5));
        CHECK(std::isnan(result.frame->depth_meters.at<float>(1, 0)));
        raw.depth = integer_depth(20, big);
        CHECK(floats.prepare(raw).status == PreparationStatus::MissingDepthScale);
    }
    DataPreparerConfig configuration;
    configuration.integer_depth_scale = 0.001;
    DataPreparer integers(configuration);
    calibrate(integers);
    for (bool big : {false, true}) {
        auto raw = raw_frame();
        raw.depth = integer_depth(20, big);
        const auto result = integers.prepare(raw);
        CHECK(result.status == PreparationStatus::Ready);
        CHECK(near(result.frame->depth_meters.at<float>(0, 0), 1.0));
        CHECK(std::isnan(result.frame->depth_meters.at<float>(0, 1)));
        CHECK(result.frame->depth_valid_mask.at<std::uint8_t>(0, 1) == 0);
        CHECK(near(result.frame->depth_meters.at<float>(1, 0), 2.5));
        CHECK(near(result.frame->depth_meters.at<float>(1, 1), 65.535));
    }
    configuration.float_depth_scale = 0.1;
    DataPreparer scaled(configuration);
    calibrate(scaled);
    CHECK(near(scaled.prepare(raw_frame()).frame->depth_meters.at<float>(0, 0), 0.25));
}

void test_preparation_rejections() {
    DataPreparer preparer;
    calibrate(preparer);
    auto raw = raw_frame();
    auto broken = gray(20);
    broken->data.resize(1);
    raw.left = broken;
    CHECK(preparer.prepare(raw).status != PreparationStatus::Ready);
    raw = raw_frame();
    broken = gray(20);
    broken->width = 1;
    raw.left = broken;
    CHECK(preparer.prepare(raw).status != PreparationStatus::Ready);
    raw = raw_frame();
    broken = gray(20, "wrong_camera");
    raw.left = broken;
    CHECK(preparer.prepare(raw).status != PreparationStatus::Ready);
    raw = raw_frame();
    raw.imu.samples = {imu(15), imu(25)};  // Start is not covered.
    CHECK(preparer.prepare(raw).status == PreparationStatus::InvalidImu);
    raw = raw_frame();
    raw.imu.samples = {imu(5), imu(25), imu(15)};
    CHECK(preparer.prepare(raw).status == PreparationStatus::InvalidImu);
    raw = raw_frame();
    auto unavailable = imu(15);
    unavailable->angular_velocity_covariance[0] = -1;
    raw.imu.samples[1] = unavailable;
    CHECK(preparer.prepare(raw).status == PreparationStatus::InvalidImu);
    raw = raw_frame();
    auto wrong_frame = imu(15);
    wrong_frame->header.frame_id = "different_imu_frame";
    raw.imu.samples[1] = wrong_frame;
    CHECK(preparer.prepare(raw).status == PreparationStatus::InvalidImu);
    raw = raw_frame();
    raw.imu.end_ns = 19;
    CHECK(preparer.prepare(raw).status != PreparationStatus::Ready);
    raw = raw_frame();
    raw.first_frame = true;
    CHECK(preparer.prepare(raw).status != PreparationStatus::Ready);
}

void test_prepare_discard_keeps_interval() {
    ImuBuffer buffer;
    fill(buffer, {0, 10, 20, 30, 40});
    FrameAssembler assembler(buffer);
    DataPreparer preparer;
    calibrate(preparer);
    enqueue(assembler, 10);
    const auto first = assembler.peek_frame();
    CHECK(first.status == FrameAssemblyStatus::Ready);
    CHECK(preparer.prepare(*first.frame).status == PreparationStatus::Ready);
    CHECK(assembler.commit_frame(first.frame->id));

    auto invalid = gray(20);
    invalid->width = 1;
    CHECK(assembler.push_left(invalid) == FramePushStatus::Accepted);
    CHECK(assembler.push_right(gray(20, "right")) == FramePushStatus::Accepted);
    CHECK(assembler.push_depth(depth(20)) == FramePushStatus::Accepted);
    const auto failed = assembler.peek_frame();
    CHECK(failed.status == FrameAssemblyStatus::Ready);
    CHECK(preparer.prepare(*failed.frame).status != PreparationStatus::Ready);
    CHECK(assembler.discard_frame(failed.frame->id));

    enqueue(assembler, 30);
    const auto next = assembler.peek_frame();
    CHECK(next.status == FrameAssemblyStatus::Ready);
    const auto prepared = preparer.prepare(*next.frame);
    CHECK(prepared.status == PreparationStatus::Ready);
    CHECK(prepared.frame->imu_start_ns == 10);
    CHECK(prepared.frame->imu_end_ns == 30);
    CHECK(prepared.frame->imu.size() == 3);
    CHECK(prepared.frame->imu[1].timestamp_ns == 20);
    CHECK(assembler.commit_frame(next.frame->id));
}

}  // namespace

int main() {
    const std::vector<std::pair<const char*, void (*)()>> tests{
        {"IMU interval boundaries and validation", test_imu_boundaries_and_validation},
        {"IMU retention, gap policy and snapshot lifetime", test_imu_retention_and_lifetime},
        {"concurrent IMU snapshots", test_concurrent_imu_snapshots},
        {"frame delivery, delayed IMU and reset identity", test_frame_delivery_and_delayed_imu},
        {"frame matching, eviction and missing history", test_frame_matching_and_history_errors},
        {"calibration, normalized data and ownership", test_calibration_and_prepared_data},
        {"color conversion and row padding", test_color_conversion_and_padding},
        {"depth byte order and explicit scale", test_depth_byte_order_and_scale},
        {"preparation rejection paths", test_preparation_rejections},
        {"preparation failure preserves the full IMU interval", test_prepare_discard_keeps_interval},
    };
    std::size_t failed = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "PASS: " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "FAIL: " << test.first << ": " << error.what() << '\n';
        }
    }
    std::cout << tests.size() - failed << '/' << tests.size() << " cases passed\n";
    return failed == 0 ? 0 : 1;
}
