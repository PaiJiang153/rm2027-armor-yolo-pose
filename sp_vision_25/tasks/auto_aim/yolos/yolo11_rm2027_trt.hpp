#ifndef AUTO_AIM__YOLO11_RM2027_TRT_HPP
#define AUTO_AIM__YOLO11_RM2027_TRT_HPP

#ifdef SP_ENABLE_TENSORRT

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{
class YOLO11RM2027TRT : public YOLOBase
{
public:
  YOLO11RM2027TRT(const std::string & config_path, bool debug);
  ~YOLO11RM2027TRT() override;

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  class TrtLogger : public nvinfer1::ILogger
  {
  public:
    void log(Severity severity, const char * msg) noexcept override;
  };

  std::string model_path_;
  bool debug_, use_roi_;

  static constexpr int kInputW = 640;
  static constexpr int kInputH = 640;
  static constexpr int kClassNum = 8;
  static constexpr int kNumKpts = 4;
  static constexpr int kKptDims = 3;
  static constexpr int kOutChannels = 4 + kClassNum + kNumKpts * kKptDims;  // 24
  static constexpr int kNumAnchors = 8400;

  float nms_threshold_ = 0.35f;
  float score_threshold_ = 0.50f;
  float side_score_threshold_ = 0.22f;

  cv::Rect roi_;
  cv::Point2f offset_;

  TrtLogger logger_;
  nvinfer1::IRuntime * runtime_ = nullptr;
  nvinfer1::ICudaEngine * engine_ = nullptr;
  nvinfer1::IExecutionContext * context_ = nullptr;
  cudaStream_t stream_ = nullptr;

  std::string input_name_ = "images";
  std::string output_name_ = "output0";
  int out_dim1_ = kOutChannels;
  int out_dim2_ = kNumAnchors;

  float * h_input_ = nullptr;
  float * h_output_ = nullptr;
  void * d_input_ = nullptr;
  void * d_output_ = nullptr;
  size_t input_bytes_ = 0;
  size_t output_bytes_ = 0;

  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;
  std::list<Armor> parse(double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace auto_aim

#endif  // SP_ENABLE_TENSORRT
#endif  // AUTO_AIM__YOLO11_RM2027_TRT_HPP
