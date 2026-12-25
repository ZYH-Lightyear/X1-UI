// Same one-process-per-request shim and archived runtime as the X1 replay study.
// Linux arm64, libstdc++ ABI, KSystem 0.3.0-f4e7 only.
#define main archived_replay_main
#include "replay.cpp"
#undef main
namespace manipulation::planning {
enum class Resource : std::uint8_t { LeftArm, RightArm, Body };
struct MotionReference {
  std::uint32_t version;
  std::string id;
  std::uint64_t seq;
  double dt;
};
struct ReferenceChannel {
  Resource resource;
  struct { size_t rows, cols; std::vector<double> values; } position;
};
}
namespace manipulation::motion {
const planning::ReferenceChannel& require_channel(const planning::MotionReference&,planning::Resource);
}
int main(){
 try {
  auto cfg=load_config("archived-mode.toml");
  auto params=JSON::parse(std::ifstream("robot_parameters.json"));
  const planning::PlanningModel model(load_controller_config(cfg,&params));
  auto src=JSON::parse(std::cin);
  auto req=planning::internal::planning_request_from_json(src);
  auto encoded=planning::internal::planning_request_to_json(req);
  if(encoded!=src) throw std::runtime_error("request roundtrip mismatch "+JSON::diff(src,encoded).dump());
  auto result=planning::plan(model,req);
  auto report=orchestration::planning_result_log_report("xquat_move",req,result,0.,"sim");
  JSON out={{"report",report}};
  if(report.find("result=SUCCESS")!=std::string::npos){
    // protocol.hpp PlanningResult: status, aligned optional<MotionReference>.
    const auto& ref=*reinterpret_cast<const planning::MotionReference*>(result.storage+8);
    if(ref.version!=3 || ref.dt!=0.002 || ref.seq!=src["snapshot"]["sequence"] || ref.id!="xquat_move")
      throw std::runtime_error("reference ABI mismatch");
    int i=src["task"]["arms"][0]["participation"]=="commanded"?0:1;
    auto res=static_cast<planning::Resource>(i);
    auto& c=motion::require_channel(ref,res);
    auto& p=c.position;
    if(c.resource!=res || p.cols!=7 || !p.rows || p.values.size()!=7*p.rows)
      throw std::runtime_error("channel ABI mismatch");
    out["dt"]=ref.dt;
    out["q"]=p.values;
  }
  std::cout<<out.dump()<<std::endl;
  std::_Exit(0);
 } catch(const std::exception& e){std::cerr<<e.what()<<std::endl;std::_Exit(1);}
}
