"""ByteTrack (Zhang et al., ECCV 2022), re-implemented from the paper.

The idea: low-confidence detections are not all noise. An object that is partly
occluded, blurred or cooling down in a thermal image often still gets a box, just a
low-scoring one. ByteTrack therefore associates twice:

1. high-score detections  <->  all tracks (tracked + recently lost), IoU
2. low-score detections   <->  tracks still unmatched after step 1, stricter IoU

Low-score boxes only extend existing tracks; they never start new ones, so clutter
does not turn into tracks. Lost tracks are kept for `track_buffer` frames so an
object that is missed briefly gets its old ID back.

Optional appearance (pass `feats` to update and set the thresholds):
- step 1 uses the BoT-SORT cost (Aharon et al., 2022): min(IoU distance, appearance
  distance), where the appearance distance only counts when the boxes overlap
  (IoU distance <= proximity_thresh) and the embeddings agree (<= appearance_thresh).
  A box the motion model placed badly can still be claimed by the right track.
- re-attach: a high-score box left over after all IoU steps, which would start a new
  ID, is first offered to lost tracks by appearance alone, within `reattach_radius`
  box heights of where the track was last seen. This is what returns the old ID to a
  person who was hidden for longer than the Kalman prediction stays useful.
Appearance distances are (1 - cosine) / 2, in [0, 1].
"""
import numpy as np

from .cmc import warp_track
from .kalman import KalmanBoxFilter, xyxy_to_cxcywh
from .track import LOST, REMOVED, TENTATIVE, TRACKED, Track, as_detections, iou_matrix, match, output


class ByteTrack:
    def __init__(self, track_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6, match_thresh=0.8,
                 second_match_thresh=0.5, unconfirmed_match_thresh=0.7, track_buffer=8,
                 fuse_score=True, kf=None, appearance_thresh=None, proximity_thresh=0.5,
                 reattach_thresh=None, reattach_radius=2.0, feat_momentum=0.9):
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh                      # max (1 - IoU) in step 1
        self.second_match_thresh = second_match_thresh        # max (1 - IoU) in step 2
        self.unconfirmed_match_thresh = unconfirmed_match_thresh
        self.track_buffer = track_buffer                      # frames a lost track is kept
        self.fuse_score = fuse_score
        self.kf = kf or KalmanBoxFilter()
        self.appearance_thresh = appearance_thresh
        self.proximity_thresh = proximity_thresh
        self.reattach_thresh = reattach_thresh
        self.reattach_radius = reattach_radius
        self.feat_momentum = feat_momentum
        self.tracks = []
        self.frame = 0
        self._next_id = 1

    def _cost(self, tracks, dets, fuse):
        pred = np.array([t.xyxy for t in tracks]).reshape(-1, 4)
        iou = iou_matrix(pred, dets[:, :4])
        if fuse and len(dets):
            iou = iou * dets[None, :, 4]  # prefer confident boxes when IoUs tie
        return 1 - iou

    @staticmethod
    def _app_dist(tracks, feats):
        """(1 - cosine) / 2 between track means and detection embeddings; 1 where either is missing."""
        d = np.ones((len(tracks), len(feats)))
        ok = np.isfinite(feats[:, 0]) if len(feats) else np.zeros(0, bool)
        for i, t in enumerate(tracks):
            if t.feat is not None and ok.any():
                f = feats[ok] / np.linalg.norm(feats[ok], axis=1, keepdims=True)
                d[i, ok] = (1 - f @ t.feat) / 2
        return d

    def _fused_cost(self, tracks, dets, feats):
        cost = self._cost(tracks, dets, self.fuse_score)
        if self.appearance_thresh is None or feats is None or cost.size == 0:
            return cost
        iou_dist = self._cost(tracks, dets, False)
        app = self._app_dist(tracks, feats)
        app[(app > self.appearance_thresh) | (iou_dist > self.proximity_thresh)] = 1.0
        return np.minimum(cost, app)

    def _reattach(self, lost, dets, feats):
        """Lost tracks vs leftover high boxes, by appearance alone near the last known position."""
        if self.reattach_thresh is None or feats is None or not lost or not len(dets):
            return [], list(range(len(dets)))
        app = self._app_dist(lost, feats)
        for i, t in enumerate(lost):
            c = (t.last_box[:2] + t.last_box[2:]) / 2
            h = t.last_box[3] - t.last_box[1]
            dc = (dets[:, :2] + dets[:, 2:4]) / 2
            far = np.linalg.norm(dc - c, axis=1) > self.reattach_radius * max(h, 1.0)
            app[i, far] = 1.0
        pairs, _, rest = match(app, self.reattach_thresh)
        return pairs, rest

    def update(self, dets, warp=None, feats=None):
        """dets: (N, 6) [x1, y1, x2, y2, score, cls]. Returns (K, 7) [id, x1, y1, x2, y2, score, cls].

        warp: optional 2x3 camera motion from the previous frame (see cmc.py).
        feats: optional (N, D) re-ID embeddings aligned with dets; NaN rows = no embedding.
        """
        self.frame += 1
        dets = as_detections(dets)
        if feats is not None:
            feats = np.asarray(feats, float) if len(dets) else np.zeros((0, 1))
            feats = feats.reshape(len(dets), feats.shape[-1] if feats.ndim > 1 else -1)
        hi = dets[:, 4] >= self.track_thresh
        high = dets[hi]
        low = dets[(dets[:, 4] >= self.low_thresh) & (dets[:, 4] < self.track_thresh)]
        hfeat = feats[hi] if feats is not None else None

        confirmed = [t for t in self.tracks if t.state in (TRACKED, LOST)]
        unconfirmed = [t for t in self.tracks if t.state == TENTATIVE]
        for t in self.tracks:
            t.predict()
            if warp is not None:
                warp_track(t, warp)

        # step 1: high-score boxes vs tracked + lost tracks
        pairs, rest_t, rest_d = match(self._fused_cost(confirmed, high, hfeat), self.match_thresh)
        for ti, di in pairs:
            confirmed[ti].update(high[di], self.frame)
            confirmed[ti].state = TRACKED
            confirmed[ti].update_feat(hfeat[di] if hfeat is not None else None, self.feat_momentum)
        long_lost = [confirmed[i] for i in rest_t if confirmed[i].state == LOST]
        high = high[rest_d]
        hfeat = hfeat[rest_d] if hfeat is not None else None

        # step 2: low-score boxes vs tracks that were being tracked until now (not long-lost ones)
        pool = [confirmed[i] for i in rest_t if confirmed[i].state == TRACKED]
        pairs, rest2, _ = match(self._cost(pool, low, False), self.second_match_thresh)
        for ti, di in pairs:
            pool[ti].update(low[di], self.frame)
        for ti in rest2:
            pool[ti].state = LOST

        # new tracks from the previous frame need a second high-score match to be confirmed
        pairs, rest_u, rest_d = match(self._cost(unconfirmed, high, self.fuse_score),
                                      self.unconfirmed_match_thresh)
        for ti, di in pairs:
            unconfirmed[ti].update(high[di], self.frame)
            unconfirmed[ti].state = TRACKED
            unconfirmed[ti].update_feat(hfeat[di] if hfeat is not None else None, self.feat_momentum)
        for ti in rest_u:
            unconfirmed[ti].state = REMOVED
        high = high[rest_d]
        hfeat = hfeat[rest_d] if hfeat is not None else None

        # re-attach: before a leftover box becomes a new ID, ask the long-lost tracks
        pairs, rest_d = self._reattach(long_lost, high, hfeat)
        for ti, di in pairs:
            t = long_lost[ti]
            t.mean, t.cov = self.kf.initiate(xyxy_to_cxcywh(high[di, :4]))   # the old motion is stale
            t.update(high[di], self.frame)
            t.state = TRACKED
            t.update_feat(hfeat[di], self.feat_momentum)
        high = high[rest_d]
        hfeat = hfeat[rest_d] if hfeat is not None else None

        for k in np.nonzero(high[:, 4] >= self.new_track_thresh)[0]:
            t = Track(self._next_id, high[k], self.frame, self.kf)
            t.update_feat(hfeat[k] if hfeat is not None else None, self.feat_momentum)
            if self.frame == 1:
                t.state = TRACKED
            self.tracks.append(t)
            self._next_id += 1

        for t in self.tracks:
            if t.state == LOST and self.frame - t.last_frame > self.track_buffer:
                t.state = REMOVED
        self.tracks = [t for t in self.tracks if t.state != REMOVED]
        return output([t for t in self.tracks if t.state == TRACKED and t.last_frame == self.frame])
