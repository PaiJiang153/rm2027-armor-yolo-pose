#ifndef AUTO_AIM__YOLO11_RM2027_HPP
#define AUTO_AIM__YOLO11_RM2027_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tasks/auto_aim/yolos/rm2027_digit_classifier.hpp"

namespace auto_aim
{
class YOLO11RM2027 : public YOLOBase
{
public:
  YOLO11RM2027(const std::string & config_path, bool debug);

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  std::string device_, model_path_;
  std::string save_path_;
  bool debug_, use_roi_;

  static constexpr int kNumKpts = 4;
  static constexpr int kKptDims = 3;  // (x, y, visibility)

  float nms_threshold_ = 0.35f;
  float score_threshold_ = 0.50f;
  float side_score_threshold_ = 0.22f;
  float digit_min_aspect_ = 0.40f;
  float digit_min_confidence_ = 0.55f;
  double min_confidence_ = 0.50;

  ov::Core core_;
  ov::CompiledModel compiled_model_;
  RM2027DigitClassifier digit_cls_;

  cv::Rect roi_;
  cv::Point2f offset_;
  cv::Mat tmp_img_;

  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;
  std::list<Armor> parse(double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO11_RM2027_HPP
