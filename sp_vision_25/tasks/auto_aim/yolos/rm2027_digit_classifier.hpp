#ifndef AUTO_AIM__RM2027_DIGIT_CLASSIFIER_HPP
#define AUTO_AIM__RM2027_DIGIT_CLASSIFIER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>
#include <string>
#include <utility>

namespace auto_aim
{

class RM2027DigitClassifier
{
public:
  bool load(const std::string & onnx_path)
  {
    if (onnx_path.empty()) return false;
    net_ = cv::dnn::readNetFromONNX(onnx_path);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    loaded_ = !net_.empty();
    return loaded_;
  }

  bool is_loaded() const { return loaded_; }

  // Takes 4 corners in trained order: 0:TL, 1:BL, 2:BR, 3:TR.
  // Returns {num_id (1=one, 3=three, 4=four, 0=sentry), softmax_confidence}.
  std::pair<int, float> classify(
    const cv::Mat & bgr_img, const std::array<cv::Point2f, 4> & pts_tl_bl_br_tr)
  {
    if (!loaded_ || bgr_img.empty()) return {-1, 0.0f};

    static const std::array<cv::Point2f, 4> kDst = {
      cv::Point2f(0.f, 0.f), cv::Point2f(0.f, 31.f), cv::Point2f(31.f, 31.f), cv::Point2f(31.f, 0.f)};
    cv::Mat M = cv::getPerspectiveTransform(pts_tl_bl_br_tr.data(), kDst.data());
    cv::Mat warped;
    cv::warpPerspective(bgr_img, warped, M, cv::Size(32, 32), cv::INTER_LINEAR);

    // Compute color-invariant max(B, G, R) / 255.0 (= HSV V channel)
    cv::Mat val(32, 32, CV_32F);
    std::array<float, 1024> sorted_vals;
    int idx = 0;
    for (int r = 0; r < 32; ++r) {
      const cv::Vec3b * src = warped.ptr<cv::Vec3b>(r);
      float * dst = val.ptr<float>(r);
      for (int c = 0; c < 32; ++c) {
        float v = static_cast<float>(std::max({src[c][0], src[c][1], src[c][2]})) / 255.0f;
        dst[c] = v;
        sorted_vals[idx++] = v;
      }
    }

    // 5th and 98th percentile contrast stretch (matches training preprocessing exactly)
    std::sort(sorted_vals.begin(), sorted_vals.end());
    const float lo = sorted_vals[51];
    const float hi = sorted_vals[1003];
    if (hi - lo > 0.08f) {
      const float inv = 1.0f / (hi - lo);
      for (int r = 0; r < 32; ++r) {
        float * p = val.ptr<float>(r);
        for (int c = 0; c < 32; ++c) {
          p[c] = std::clamp((p[c] - lo) * inv, 0.0f, 1.0f);
        }
      }
    }

    // Blob shape [1, 1, 32, 32]
    cv::Mat blob = cv::dnn::blobFromImage(val, 1.0, cv::Size(32, 32), cv::Scalar(), false, false, CV_32F);
    net_.setInput(blob);
    cv::Mat logits = net_.forward();
    const float * ptr = logits.ptr<float>(0);

    float max_l = *std::max_element(ptr, ptr + 4);
    float sum_e = 0.0f;
    float probs[4];
    for (int i = 0; i < 4; ++i) {
      probs[i] = std::exp(ptr[i] - max_l);
      sum_e += probs[i];
    }
    int best_i = 0;
    for (int i = 1; i < 4; ++i) {
      if (probs[i] > probs[best_i]) best_i = i;
    }

    // Digit index -> sp_vision num_id: 0:'1'->1(one), 1:'3'->3(three), 2:'4'->4(four), 3:'7'->0(sentry)
    static constexpr int kDigitToNumId[4] = {1, 3, 4, 0};
    return {kDigitToNumId[best_i], probs[best_i] / sum_e};
  }

private:
  cv::dnn::Net net_;
  bool loaded_ = false;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__RM2027_DIGIT_CLASSIFIER_HPP
