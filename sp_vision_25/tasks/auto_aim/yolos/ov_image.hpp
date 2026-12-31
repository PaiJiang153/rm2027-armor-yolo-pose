#ifndef AUTO_AIM__OV_IMAGE_HPP
#define AUTO_AIM__OV_IMAGE_HPP

#include <algorithm>
#include <limits>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <stdexcept>

namespace auto_aim::ov_image
{
// Training and export use an NCHW graph. Both C++ paths submit a BGR image directly
// into request-owned NHWC storage, including the black padding to the right/bottom.
inline std::shared_ptr<ov::Model> with_bgr_input(const std::shared_ptr<ov::Model> & model)
{
  const auto shape = model->input().get_partial_shape();
  if (!shape.is_static() || shape.size() != 4 || shape[0] != 1 || shape[1] != 3) {
    throw std::invalid_argument("Expected a static OpenVINO input with shape [1,3,H,W]");
  }
  auto dims = shape.to_shape();
  for (size_t extent : {dims[2], dims[3]}) {
    if (!extent || extent > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("Invalid OpenVINO image dimensions");
    }
  }
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();
  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, shape[2], shape[3], 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);
  input.model().set_layout("NCHW");
  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);
  ppp.output().tensor().set_element_type(ov::element::f32);
  return ppp.build();
}

inline double fill(ov::Tensor tensor, const cv::Mat & img)
{
  if (img.empty() || img.type() != CV_8UC3) throw std::invalid_argument("Expected an 8-bit BGR image");
  const auto dims = tensor.get_shape();
  const int h = static_cast<int>(dims.at(1)), w = static_cast<int>(dims.at(2));
  const double scale = std::min(double(w) / img.cols, double(h) / img.rows);
  const cv::Size size(
    std::clamp(static_cast<int>(img.cols * scale), 1, w),
    std::clamp(static_cast<int>(img.rows * scale), 1, h));
  cv::Mat canvas(h, w, CV_8UC3, tensor.data<uint8_t>(), tensor.get_strides().at(1));
  canvas.setTo(cv::Scalar::all(0));
  cv::resize(img, canvas(cv::Rect(cv::Point(), size)), size);
  return scale;
}
}  // namespace auto_aim::ov_image
#endif
