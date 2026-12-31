// Offline only. No camera, control board or socket is initialized.
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "io/cboard.hpp"
#include "tasks/auto_aim/multithread/mt_detector.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tasks/auto_aim/yolos/ov_image.hpp"
#include "tasks/auto_buff/buff_config.hpp"

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

static_assert(std::has_virtual_destructor_v<auto_aim::YOLOBase>);

namespace
{
void check(bool pass, const char * reason)
{
  if (!pass) throw std::runtime_error(reason);
}

void check_input_geometry()
{
  ov::Tensor t(ov::element::u8, {1, 544, 960, 3});
  const cv::Mat landscape(1080, 1920, CV_8UC3, cv::Scalar(20, 30, 40));
  cv::Mat pixels(544, 960, CV_8UC3, t.data<uint8_t>());
  check(auto_aim::ov_image::fill(t, landscape) == 0.5, "wrong width-limited scale");
  check(pixels.at<cv::Vec3b>(539, 959) == cv::Vec3b(20, 30, 40), "lost BGR pixels");
  check(cv::countNonZero(pixels.rowRange(540, 544).reshape(1)) == 0, "bottom padding");
  const cv::Mat square(640, 640, CV_8UC3, cv::Scalar::all(230));
  check(auto_aim::ov_image::fill(t, square) == 0.85, "wrong height-limited scale");
  check(cv::countNonZero(pixels.colRange(544, 960).reshape(1)) == 0, "stale right padding");
}

void check_mode_and_config()
{
  const auto now = Clock::now();
  const io::ControlState state{io::Mode::auto_aim, 0, now - 500ms};
  check(state.accepts(io::Mode::auto_aim, now - 199ms, now), "fresh frame dropped");
  check(!state.accepts(io::Mode::auto_aim, now - 200ms, now), "expired frame accepted");
  check(!state.accepts(io::Mode::auto_aim, now + 1ms, now), "future frame accepted");
  check(!state.accepts(io::Mode::big_buff, now, now), "wrong mode accepted");
  const io::ControlState reentered{io::Mode::auto_aim, 0, now - 5ms};
  check(!reentered.accepts(io::Mode::auto_aim, now - 10ms, now), "pre-switch input replayed");
  const io::ControlState idle{io::Mode::idle, 0, now};
  check(!idle.accepts(io::Mode::idle, now, now), "idle accepted control");

  io::ControlState live{io::Mode::auto_aim, 25, now - 500ms, now, 200ms};
  check(live.accepts(io::Mode::auto_aim, now + 190ms, now + 199ms), "live mode rejected");
  check(!live.accepts(io::Mode::auto_aim, now + 190ms, now + 200ms),
        "fresh camera frame bypassed mode timeout");
  const auto stale = live.snapshot(now + 200ms);
  check(stale.mode == io::Mode::idle && stale.bullet_speed == 0 && stale.mode_since != live.mode_since,
        "stale mode did not signal a reset");
  check(live.start_for(io::Mode::auto_aim, now + 199ms) == live.mode_since,
        "regular heartbeat reset the mode");
  check(live.start_for(io::Mode::small_buff, now + 50ms) == now + 50ms,
        "different mode kept the prior epoch");
  live.mode_since = live.start_for(io::Mode::auto_aim, now + 210ms);
  live.last_heartbeat = now + 210ms;
  check(!live.accepts(io::Mode::auto_aim, now + 209ms, now + 211ms),
        "same-mode recovery replayed a pre-timeout frame");
  check(live.accepts(io::Mode::auto_aim, now + 210ms, now + 211ms), "same-mode recovery failed");

  auto cfg = YAML::Load("{model: sample.xml, fire_gap_time: 0.7, predict_time: 0.12}");
  check(auto_buff::buff_enabled(cfg), "legacy buff configuration disabled");
  cfg["enable_buff"] = false;
  check(!auto_buff::buff_enabled(cfg), "explicit disable ignored");
  check(!auto_buff::buff_enabled(YAML::Load("{}")), "aim-only config requires buff");
  bool rejected = false;
  try {
    check_input_geometry();
    auto_buff::buff_enabled(YAML::Load("{enable_buff: true}"));
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "incomplete enabled buff configuration accepted");
}

void check_command_encoding()
{
  constexpr auto id = 0x123;
  const auto valid = io::encode_command(id, {true, true, -3.2768, 3.2767, 3.2767});
  check(valid.can_id == id && valid.can_dlc == 8 && valid.data[0] == 1 && valid.data[1] == 1 &&
          valid.data[2] == 0x80 && valid.data[3] == 0 && valid.data[4] == 0x7f &&
          valid.data[5] == 0xff && valid.data[6] == 0x7f && valid.data[7] == 0xff,
        "signed big-endian endpoints changed");
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const auto inf = std::numeric_limits<double>::infinity();
  for (double distance : {3.2768, 5.0, -1.0, inf, nan}) {
    const auto frame = io::encode_command(id, {true, false, 0.125, -0.125, distance});
    check(frame.data[0] == 1 && frame.data[1] == 0 && frame.data[2] == 0x04 &&
            frame.data[3] == 0xe2 && frame.data[4] == 0xfb && frame.data[5] == 0x1e &&
            frame.data[6] == 0 && frame.data[7] == 0,
          "invalid distance corrupted command payload");
  }
  for (double angle : {-3.2769, 3.2768, -inf, inf, nan}) {
    for (const auto & frame : {io::encode_command(id, {true, true, angle, 0.1, 1}),
                               io::encode_command(id, {true, true, -0.1, angle, 1})}) {
      for (const auto byte : frame.data) check(byte == 0, "invalid angle left a nonzero command");
    }
  }
}

void check_async(const std::string & config_path, const std::string & calib)
{
  auto_aim::YOLO sync(config_path, false);
  auto_aim::multithread::MultiThreadDetector async(config_path);
  std::vector<cv::Mat> frames;
  std::vector<std::list<auto_aim::Armor>> expected;
  for (const auto & name : {"B1_53a1f584ac_f000240.jpg", "R3_7de94c52bd_f002280.jpg"}) {
    auto img = cv::imread(calib + "/" + name);
    check(img.rows == 640 && img.cols == 640, "expected a 640x640 calibration image");
    // Original calibration images are top-left aligned with padding below row 360.
    frames.push_back(img.rowRange(0, 360).clone());
    frames.push_back(cv::Mat::zeros(360, 640, CV_8UC3));
  }
  for (const auto & frame : frames) expected.push_back(sync.detect(frame));
  check(!expected[0].empty() && expected[1].empty(), "invalid positive/blank baseline");

  // Alternate positive and empty frames. Overwrite the caller's buffer before waiting.
  const auto start = Clock::now();
  const size_t count = frames.size() * 3;
  for (size_t i = 0; i < count; ++i) {
    auto img = frames[i % frames.size()].clone();
    async.push(img, start + std::chrono::milliseconds(i));
    img.setTo(cv::Scalar::all(255));
  }
  for (size_t i = 0; i < count; ++i) {
    check(!async.empty(), "queued frame missing");
    auto [img, found, t] = async.debug_pop();
    const auto index = i % frames.size();
    check(t == start + std::chrono::milliseconds(i), "out-of-order timestamp");
    check(cv::norm(img, frames[index], cv::NORM_INF) == 0, "original frame overwritten");
    check(found.size() == expected[index].size(), "asynchronous detection count differs");
    auto result = found.begin();
    for (const auto & ref : expected[index]) {
      check(result->color == ref.color && result->name == ref.name, "asynchronous ID differs");
      check(cv::norm(result->center - ref.center) < 1.5, "asynchronous center differs");
      ++result;
    }
  }
  async.push(frames.front(), start);
  async.clear();
  check(async.empty(), "stale frame survived queue clear");
}
}  // namespace

int main(int argc, char ** argv)
{
  try {
    check_mode_and_config();
    check_command_encoding();
    check_async(argc > 1 ? argv[1] : "configs/rm2027.yaml", argc > 2 ? argv[2] : "../calib_640");
    std::cout << "PASS: configuration, mode expiry, CAN encoding and 12 queued OpenVINO frames\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
