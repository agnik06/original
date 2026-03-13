#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <vector>

#include "tracking_utils.hpp"

namespace byte_track {
template <typename T> using Tlwh = Eigen::Matrix<T, 1, 4, Eigen::RowMajor>;

template <typename T> using Tlbr = Eigen::Matrix<T, 1, 4, Eigen::RowMajor>;

template <typename T> using Xyah = Eigen::Matrix<T, 1, 4, Eigen::RowMajor>;

template <typename T> class Rect {
public:
  Tlwh<T> tlwh;

  Rect() = default;
  Rect(const T &x, const T &y, const T &width, const T &height);

  ~Rect();

  const T &x() const;
  const T &y() const;
  const T &width() const;
  const T &height() const;

  T &x();
  T &y();
  T &width();
  T &height();

  const T &tl_x() const;
  const T &tl_y() const;
  T br_x() const;
  T br_y() const;

  Tlbr<T> getTlbr() const;
  Xyah<T> getXyah() const;

  float calcIoU(const Rect<T> &other) const;
};

template <typename T> Rect<T> generate_rect_by_tlbr(const Tlbr<T> &tlbr);

template <typename T> Rect<T> generate_rect_by_xyah(const Xyah<T> &xyah);

} // namespace byte_track

namespace byte_track {
struct Object {
  Rect<float> rect;
  int label;
  float prob;

  Object(const Rect<float> &_rect, const int &_label, const float &_prob);
};
} // namespace byte_track

namespace byte_track {
class KalmanFilter {
public:
  using DetectBox = Xyah<float>;

  using StateMean = Eigen::Matrix<float, 1, 8, Eigen::RowMajor>;
  using StateCov = Eigen::Matrix<float, 8, 8, Eigen::RowMajor>;

  using StateHMean = Eigen::Matrix<float, 1, 4, Eigen::RowMajor>;
  using StateHCov = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;

  KalmanFilter(const float &std_weight_position = 1. / 20,
               const float &std_weight_velocity = 1. / 160);

  void initiate(StateMean &mean, StateCov &covariance,
                const DetectBox &measurement);

  void predict(StateMean &mean, StateCov &covariance);

  void update(StateMean &mean, StateCov &covariance,
              const DetectBox &measurement);

private:
  float std_weight_position_;
  float std_weight_velocity_;

  Eigen::Matrix<float, 8, 8, Eigen::RowMajor> motion_mat_;
  Eigen::Matrix<float, 4, 8, Eigen::RowMajor> update_mat_;

  void project(StateHMean &projected_mean, StateHCov &projected_covariance,
               const StateMean &mean, const StateCov &covariance);
};
} // namespace byte_track

namespace byte_track {
enum class STrackState {
  New = 0,
  Tracked = 1,
  Lost = 2,
  Removed = 3,
};

class STrack {
public:
  STrack(const Rect<float> &rect, const float &score, const int label);
  ~STrack();

  const Rect<float> &getRect() const;
  const STrackState &getSTrackState() const;

  const bool &isActivated() const;
  const float &getScore() const;
  const size_t &getTrackId() const;
  const size_t &getFrameId() const;
  const size_t &getStartFrameId() const;
  const size_t &getTrackletLength() const;
  const size_t &getLabelId() const;

  void activate(const size_t &frame_id, const size_t &track_id);
  void reActivate(const STrack &new_track, const size_t &frame_id,
                  const int &new_track_id = -1);

  void predict();
  void update(const STrack &new_track, const size_t &frame_id);

  void markAsLost();
  void markAsRemoved();

private:
  KalmanFilter kalman_filter_;
  KalmanFilter::StateMean mean_;
  KalmanFilter::StateCov covariance_;

  Rect<float> rect_;
  STrackState state_;

  bool is_activated_;
  float score_;
  size_t track_id_;
  size_t frame_id_;
  size_t start_frame_id_;
  size_t tracklet_len_;

  size_t label_id_;

  void updateRect();
};
} // namespace byte_track

namespace byte_track {
int lapjv_internal(const size_t n, double *cost[], int *x, int *y);
}

namespace byte_track {
class BYTETracker {
public:
  using STrackPtr = std::shared_ptr<STrack>;

  BYTETracker(const int &frame_rate = 30, const int &track_buffer = 30,
              const float &track_thresh = 0.3, const float &high_thresh = 0.6,
              const float &match_thresh = 0.8);
  ~BYTETracker();

  std::vector<STrackPtr> update(const std::vector<Object> &objects);

private:
  std::vector<STrackPtr>
  jointStracks(const std::vector<STrackPtr> &a_tlist,
               const std::vector<STrackPtr> &b_tlist) const;

  std::vector<STrackPtr>
  subStracks(const std::vector<STrackPtr> &a_tlist,
             const std::vector<STrackPtr> &b_tlist) const;

  void removeDuplicateStracks(const std::vector<STrackPtr> &a_stracks,
                              const std::vector<STrackPtr> &b_stracks,
                              std::vector<STrackPtr> &a_res,
                              std::vector<STrackPtr> &b_res) const;

  void linearAssignment(const std::vector<std::vector<float>> &cost_matrix,
                        const int &cost_matrix_size,
                        const int &cost_matrix_size_size, const float &thresh,
                        std::vector<std::vector<int>> &matches,
                        std::vector<int> &b_unmatched,
                        std::vector<int> &a_unmatched) const;

  std::vector<std::vector<float>>
  calcIouDistance(const std::vector<STrackPtr> &a_tracks,
                  const std::vector<STrackPtr> &b_tracks) const;

  std::vector<std::vector<float>>
  calcIous(const std::vector<Rect<float>> &a_rect,
           const std::vector<Rect<float>> &b_rect) const;

  double execLapjv(const std::vector<std::vector<float>> &cost,
                   std::vector<int> &rowsol, std::vector<int> &colsol,
                   bool extend_cost = false,
                   float cost_limit = std::numeric_limits<float>::max(),
                   bool return_cost = true) const;

private:
  const float track_thresh_;
  const float high_thresh_;
  const float match_thresh_;
  const size_t max_time_lost_;

  size_t frame_id_;
  size_t track_id_count_;

  std::vector<STrackPtr> tracked_stracks_;
  std::vector<STrackPtr> lost_stracks_;
  std::vector<STrackPtr> removed_stracks_;
};
} // namespace byte_track
