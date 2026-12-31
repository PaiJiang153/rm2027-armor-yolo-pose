#ifndef AUTO_BUFF__BUFF_CONFIG_HPP
#define AUTO_BUFF__BUFF_CONFIG_HPP

#include <yaml-cpp/yaml.h>

#include <stdexcept>

namespace auto_buff
{
// Old all-in-one configs have all three keys and no enable_buff flag.
inline bool buff_enabled(const YAML::Node & yaml)
{
  const bool configured = yaml["model"] && yaml["fire_gap_time"] && yaml["predict_time"];
  if (!yaml["enable_buff"]) return configured;
  if (!yaml["enable_buff"].as<bool>()) return false;
  if (!configured) {
    throw std::invalid_argument("enable_buff requires model, fire_gap_time and predict_time");
  }
  return true;
}
}  // namespace auto_buff

#endif
