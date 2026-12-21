#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>

#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_ros2/components/mode.hpp>
#include <px4_ros2/control/setpoint_types/experimental/rover/speed_rate.hpp>
#include <px4_ros2/control/setpoint_types/experimental/rover/speed_steering.hpp>
#include <rclcpp/rclcpp.hpp>

namespace {
using namespace std::chrono_literals;
using px4_msgs::msg::VehicleCommand;
using px4_msgs::msg::VehicleLocalPosition;
using px4_msgs::msg::VehicleStatus;
using Clock = std::chrono::steady_clock;
constexpr auto status_max_age = 600ms;
constexpr auto hold_mode = VehicleStatus::NAVIGATION_STATE_AUTO_LOITER;

int64_t tick()
{
  return std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count() / 100;
}

struct Setpoint
{
  float speed;
  float steering;
};

class RegisteredRover final : public px4_ros2::ModeBase
{
public:
  RegisteredRover(rclcpp::Node &node, const std::string &prefix, uint8_t system_id,
                  int64_t run_id, const std::string &input, std::ostream &log, bool ackermann)
    : ModeBase(node, Settings{"Perga SITL R5"}.preventArming(true), prefix),
      system_id_(system_id), run_id_(run_id), input_(input), log_(log)
  {
    if (ackermann) {
      steering_drive_ = std::make_shared<px4_ros2::RoverSpeedSteeringSetpointType>(*this);
    } else {
      rate_drive_ = std::make_shared<px4_ros2::RoverSpeedRateSetpointType>(*this);
    }
    status_subscription_ = node.create_subscription<VehicleStatus>(
      prefix + "fmu/out/vehicle_status_v1", rclcpp::SensorDataQoS(),
      [this](VehicleStatus::SharedPtr message) {
        if (message->system_id != system_id_ || message->vehicle_type != VehicleStatus::VEHICLE_TYPE_ROVER) {
          status_.reset();
          return;
        }
        if (status_ && message->timestamp < status_->timestamp) {
          halted_ = true;
        }
        status_ = message;
        status_time_ = Clock::now();
      });
    position_subscription_ = node.create_subscription<VehicleLocalPosition>(
      prefix + "fmu/out/vehicle_local_position_v1", rclcpp::SensorDataQoS(),
      [this](VehicleLocalPosition::SharedPtr message) {
        if (!status_ || !message->v_xy_valid) {
          velocity_mps_ = std::numeric_limits<float>::quiet_NaN();
          return;
        }
        velocity_mps_ = std::hypot(message->vx, message->vy);
        velocity_time_ = Clock::now();
      });
    command_ = node.create_publisher<VehicleCommand>(prefix + "fmu/in/vehicle_command", 1);
    starter_ = node.create_wall_timer(100ms, [this] { try_start(); });
  }

  void onActivate() override
  {
    halted_ = halted_ || requests_ == 0 || !read();
    audit("registered_mode_entered");
  }

  void onDeactivate() override
  {
    finished_ = true;
    audit("stream_stopped");
  }

  bool finished() const { return finished_; }

  void updateSetpoint(float) override
  {
    const auto next = read();
    if (!halted_ && healthy() && next) {
      publish(*next);
      return;
    }
    if (!halted_) {
      audit("stop_latched");
    }
    halted_ = true;
    publish({0.0f, 0.0f});

    const auto now = Clock::now();
    if (!healthy() || !(velocity_mps_ < 0.07f) || now - velocity_time_ > status_max_age) {
      stopped_since_.reset();
    } else if (!stopped_since_) {
      stopped_since_ = now;
    } else if (now - *stopped_since_ >= 400ms && now - last_hold_request_ >= 500ms) {
      set_mode(hold_mode);
      last_hold_request_ = now;
      audit("hold_requested");
    }
  }

  void audit(const char *name, const std::string &details = "")
  {
    log_ << "{\"event\":\"" << name << "\",\"tick\":" << tick() << ",\"run_id\":" << run_id_
         << details << '}' << std::endl;
    if (!log_) {
      halted_ = true;
    }
  }

private:
  void try_start()
  {
    std::error_code error;
    if (std::filesystem::exists(input_ + ".stop", error)) {
      halted_ = true;
      if (!isActive() && (requests_ == 0 || Clock::now() - last_request_ >= 2s)) {
        finished_ = true;
        audit("stream_stopped");
      }
      return;
    }
    if (finished_ || halted_ || requests_ >= 6 || id() == kModeIDInvalid || !healthy() ||
        status_->nav_state != hold_mode || Clock::now() - last_request_ < 500ms) {
      return;
    }
    const auto next = read();
    if (!next || (next->speed == 0 && next->steering == 0)) {
      return;
    }
    set_mode(id());
    last_request_ = Clock::now();
    ++requests_;
    audit("registered_mode_requested");
  }

  bool healthy() const
  {
    return status_ && Clock::now() - status_time_ <= status_max_age &&
      status_->arming_state == VehicleStatus::ARMING_STATE_ARMED && !status_->failsafe;
  }

  std::optional<Setpoint> read() const
  {
    std::ifstream stream(input_);
    int64_t run_id, stamp;
    Setpoint next{};
    char extra;
    if (!(stream >> run_id >> stamp >> next.speed >> next.steering) || (stream >> extra)) {
      return std::nullopt;
    }
    const auto now = tick();
    if (run_id != run_id_ || stamp < now - 3 || stamp > now ||
        !std::isfinite(next.speed) || !std::isfinite(next.steering) ||
        (steering_drive_ && std::abs(next.steering) > 1.0f)) {
      return std::nullopt;
    }
    return next;
  }

  void publish(Setpoint next)
  {
    if (steering_drive_) {
      steering_drive_->update(next.speed, next.steering);
    } else {
      rate_drive_->update(next.speed, next.steering);
    }
    const char *field = steering_drive_ ? ",\"steering_normalized\":" : ",\"yaw_ned_rad_s\":";
    audit("setpoint", ",\"mode_active\":true,\"forward_mps\":" + std::to_string(next.speed) +
      field + std::to_string(next.steering));
  }

  void set_mode(uint8_t mode)
  {
    VehicleCommand command{};
    command.command = VehicleCommand::VEHICLE_CMD_SET_NAV_STATE;
    command.param1 = mode;
    command.target_system = system_id_;
    command.target_component = 1;
    command.source_system = system_id_;
    command.source_component = 191;
    command.from_external = true;
    command_->publish(command);
  }

  const uint8_t system_id_;
  const int64_t run_id_;
  const std::string input_;
  std::ostream &log_;
  std::shared_ptr<px4_ros2::RoverSpeedRateSetpointType> rate_drive_;
  std::shared_ptr<px4_ros2::RoverSpeedSteeringSetpointType> steering_drive_;
  rclcpp::Subscription<VehicleStatus>::SharedPtr status_subscription_;
  rclcpp::Subscription<VehicleLocalPosition>::SharedPtr position_subscription_;
  rclcpp::Publisher<VehicleCommand>::SharedPtr command_;
  rclcpp::TimerBase::SharedPtr starter_;
  VehicleStatus::SharedPtr status_;
  Clock::time_point status_time_{};
  Clock::time_point last_request_{};
  Clock::time_point last_hold_request_{};
  Clock::time_point velocity_time_{};
  std::optional<Clock::time_point> stopped_since_;
  float velocity_mps_ = std::numeric_limits<float>::quiet_NaN();
  int requests_ = 0;
  bool halted_ = false;
  bool finished_ = false;
};
}  // namespace

int main(int argc, char **argv)
{
  const bool ackermann = argc == 8 && std::string(argv[7]) == "--ackermann";
  if ((argc != 7 && !ackermann) || std::string(argv[1]) != "--sitl-only") {
    return 2;
  }
  const std::string ns = argv[2];
  const std::string system_id_text = argv[3];
  const std::string run_id_text = argv[4];
  if (!std::regex_match(ns, std::regex("[a-zA-Z][a-zA-Z0-9_]*")) ||
      !std::regex_match(system_id_text, std::regex("[1-9][0-9]{0,2}")) ||
      !std::regex_match(run_id_text, std::regex("[1-9][0-9]{0,18}"))) {
    return 2;
  }
  const int system_id = std::stoi(system_id_text);
  int64_t run_id;
  try {
    run_id = std::stoll(run_id_text);
  } catch (const std::out_of_range &) {
    return 2;
  }
  std::ofstream log(argv[6]);
  if (system_id > 255 || !log) {
    return 2;
  }
  rclcpp::init(1, argv);
  auto node = std::make_shared<rclcpp::Node>("perga_registered_rover");
  RegisteredRover mode(*node, "/" + ns + "/", static_cast<uint8_t>(system_id), run_id, argv[5], log, ackermann);
  if (!mode.doRegister()) {
    rclcpp::shutdown();
    return 1;
  }
  mode.audit("bridge_started");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  while (rclcpp::ok() && !mode.finished()) {
    executor.spin_once(100ms);
  }
  const bool confirmed_release = mode.finished();
  rclcpp::shutdown();
  return confirmed_release ? 0 : 1;
}
