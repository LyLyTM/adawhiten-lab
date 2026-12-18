# adawhiten-lab

Mô phỏng đồ chơi của **AdaWhiten** (arXiv:2612.28368, nộp 17/12/2026): chọn
thích ứng giữa factor *whitened* và *unwhitened* khi nén low-rank expert MoE,
dùng ước lượng ΔKL teacher→student qua gradient KL cache + xấp xỉ Fisher,
giữ nguyên ngân sách tham số.

**English summary.** Toy numpy simulation of AdaWhiten-style adaptive factor
selection for low-rank MoE compression. 16 experts (64×64), anisotropic
per-expert activation covariances, a downstream head with anisotropic
sensitivity, calibration tokens split by lognormal expert popularity, and
per-expert calibration/eval shift. Findings: reconstruction-error selection
is vacuous (it always picks the whitened factor, and recon gain correlates
≈ −0.08 with KL gain); Fisher-proxy selection recovers ~69% of the oracle
gap in the default regime and ~90% when calibration is scarce, but fails
when the proxy distribution itself is shifted; partial whitening and ridge
regularisation help but lose to selection; a beyond-paper two-sided
"Fisher-whitened" candidate (whiten input by Σ and output by the head/Fisher
metric) beats even oracle selection by a wide margin, and keeps winning
under substantial metric noise. 18 unit tests, 14 benchmark tables (~140 s).

## Mô hình

- `E = 16` expert, mỗi expert là ma trận `W_e` 64×64 phổ suy giảm; token
  route tới expert `e` có `x ~ N(0, Σ_e)`, `cond(Σ_e) ~ 100` và khác nhau
  theo expert. Đầu ra `y = W_e x` qua head `H` (32×64) có độ nhạy dị hướng
  (tỉ số kỳ dị 10); teacher là `softmax(Hy/T)`.
- Mỗi expert nén về rank `r` bằng một trong hai ứng viên cùng ngân sách
  (`2·d·r` tham số): *unwhitened* = truncated SVD của `W_e` (tối ưu
  Frobenius); *whitened* = truncated SVD của `W_e Σ̂^{1/2}` rồi bỏ whitening
  (tối ưu lỗi tái tạo có trọng số activation theo Σ̂ calibration).
- Chế độ mặc định: trung bình 512 token calibration/expert nhưng chia theo
  độ phổ biến lognormal (skew 1,2 — expert hiếm chỉ thấy vài chục token nên
  Σ̂ nhiễu), và phân phối calibration lệch khỏi eval theo từng expert
  (shift ~0,3 ± 0,25). Đây là hai cơ chế làm whitening đôi khi hại.
- Chiến lược chọn: always-unwhitened, always-whitened, recon-select (lỗi tái
  tạo calibration thấp hơn), Fisher-select (điểm proxy
  `½·E[dᵀFd]`, `d = H(Ŵ−W)x/T`, `F = diag(p) − ppᵀ` trên token proxy),
  oracle-select (KL eval thật thấp hơn). Ngoài bài báo: *partial whitening*
  (trộn Σ̂ về phía identity theo α) và *Fisher-whitened* (whiten hai phía:
  đầu vào theo Σ̂, đầu ra theo metric `HᵀE[diag(p)]H/T²`).
- Chỉ số: KL(teacher‖student) trên token eval held-out, trung bình theo
  expert và 4 seed. Chạy: `python benchmarks/bench_adawhiten.py`,
  test: `python -m unittest discover -s tests`.

## Phát hiện chính (r = 8, chế độ mặc định trừ khi ghi khác)

1. **Recon-select là rỗng.** Whitened thắng lỗi tái tạo calibration ở
   100% expert (nó tối ưu đúng metric đó), nên recon-select trùng hệt
   always-whitened ở mọi bảng. Tệ hơn, tương quan giữa *mức* lợi recon và
   mức lợi KL là **−0,08**: lỗi tái tạo cục bộ không chứa thông tin về KL.
   Đây là phiên bản đồ chơi của khẳng định trung tâm của bài báo.
2. **Fisher-select thu hồi phần lớn khoảng oracle.** Mặc định:
   unwhitened 0,14778 / whitened 0,12650 / Fisher **0,12456** / oracle
   0,12369 — thu hồi 69% khoảng whitened→oracle, đồng thuận oracle 90,6%
   expert (tương quan proxy-diff/KL-diff 0,85). Whitened chỉ thắng KL ở
   81% expert dù thắng recon ở 100%.
3. **Selection giá trị nhất khi calibration khan hiếm.** Trung bình
   64 token/expert (expert hiếm ~8 token): always-whitened *thua*
   unwhitened (0,15577 vs 0,14998), Fisher-select 0,14250 thắng cả hai,
   thu hồi 90% khoảng tới oracle 0,14100. Ngược lại calibration 4096:
   whitened thắng 97% expert và Fisher-select (0,11746) không còn hơn
   always-whitened (0,11719) — chọn lựa chỉ còn là nhiễu proxy.
4. **Nhưng proxy lệch phân phối thì selection sụp.** Shift calibration
   0,5: Fisher thu hồi 38% khoảng oracle; shift 0,75: 22%; shift 1,0
   (calibration hoàn toàn khác eval): Fisher 0,16998 ≈ always-whitened
   0,17380, trong khi oracle 0,14685 ≈ unwhitened. Proxy chấm trên cùng
   phân phối đã lệch nên không thấy whitening hại. AdaWhiten kế thừa
   nguyên vẹn điểm mù calibration của phương pháp nền.
5. **Whitening chỉ đáng khi Σ dị hướng thật.** Regime sạch (không
   skew/shift): cond(Σ)=1 whitened thua nhẹ (0,14835 vs 0,14799, thắng
   44% expert) nhưng Fisher-select vẫn lời (0,14507) nhờ khai thác khác
   biệt từng expert; cond ≥ 300 whitened thắng 100% expert và giá trị
   selection về 0. Lợi whitening tăng đơn điệu theo cond (0,09039 ở
   cond 1000).
6. **Đầu ra dị hướng càng mạnh, selection càng đáng.** Head anisotropy
   1→100: khoảng Fisher thu hồi tăng, ở anisotropy 100 Fisher 0,12219 vs
   whitened 0,12574 (thu hồi 87%). Whitening tối ưu metric đầu vào và mù
   trước hướng đầu ra nào quan trọng — đó là chỗ proxy Fisher ăn tiền.
7. **Partial whitening / ridge giúp nhưng thua selection.** α tối ưu ~0,7
   cho 0,12532, ridge ε=0,3 cho whitened 0,12511 — cả hai tốt hơn
   always-whitened 0,12650 nhưng thua Fisher-select 0,12456. Co rút toàn
   cục không thay được quyết định từng expert.
8. **Ngoài bài báo: Fisher-whitened hai phía thắng cả oracle-select.**
   Whiten đầu vào theo Σ̂ và đầu ra theo metric Fisher của head cho KL
   **0,05418** ở r=8 — hơn oracle-select (0,12369) 2,3×, và khoảng cách
   nới ra khi rank tăng (r=24: 0,00159 vs 0,02236) hay head dị hướng
   mạnh (anisotropy 100: 0,01838). Metric nhiễu vẫn bền: nhiễu head 30%
   → 0,06020, nhiễu 100% → 0,09843 (vẫn thắng selection), nhiễu 300% →
   0,14602 ≈ unwhitened. Lưu ý: đồ chơi biết head chính xác; model thật
   metric đầu ra phải ước lượng qua các lớp sau phi tuyến, nên đây là
   cận trên của ý tưởng "chọn metric đúng thay vì chọn giữa hai metric
   sai", không phải kết quả triển khai được nguyên văn.
9. **Proxy rẻ và bão hoà sớm.** 64 token proxy/expert đã đồng thuận
   oracle 89,1%; 256→1024 không cải thiện (90,6% cả hai). Proxy lấy từ
   phân phối eval (không thực tế) chỉ nâng đồng thuận lên 93,8% —
   nút thắt là xấp xỉ bậc hai + lệch phân phối, không phải cỡ mẫu proxy.
10. **Joint top-2: hạng tử chéo có giá trị thật.** Route top-2 trọng số
    0,7/0,3: always-whitened thua unwhitened (0,08923 vs 0,08718, vì
    Σ̂ của từng expert không khớp hiệp phương sai token dùng chung),
    Fisher độc lập từng expert 0,08718, Fisher joint (kèm hạng tử chéo
    `2g₁g₂d₁ᵀFd₂`) 0,08634, oracle joint 0,08358. Chọn joint như bài báo
    mô tả không phải trang trí.
11. **Trọng số phổ biến làm whitening trông tốt hơn.** KL có trọng số
    theo độ phổ biến: whitened 0,11860 / Fisher 0,11824 / oracle 0,11800
    (so không trọng số 0,12650/0,12456/0,12369) — expert phổ biến có
    nhiều token calibration nên whitening hoạt động đúng chỗ quan trọng;
    trung bình không trọng số phóng đại hại của expert hiếm. Nhưng
    unwhitened lại tệ hơn khi có trọng số (0,15135 vs 0,14778).
12. **Nhiệt độ teacher không đổi kết luận.** T = 0,5→4,0 chỉ co giãn KL
    (~1/T²), thứ hạng phương pháp và tỉ lệ expert whitened thắng (81%)
    không đổi.

## Giới hạn của mô phỏng

- Một lớp MoE tuyến tính + head tuyến tính; không có phi tuyến
  gate/up/down, không lớp sau, routing cố định top-1 (trừ bảng joint
  top-2). Metric Fisher-whitened biết head thật nên là cận trên.
- Σ_e Gaussian, shift mô hình hoá bằng trộn về một rotation độc lập;
  calibration thật lệch theo cách có cấu trúc hơn.
- Số liệu bài báo gốc (perplexity/zero-shot trên MoE thật) chưa tự tái
  lập; đây là kiểm chứng cơ chế, không phải tái lập kết quả.

## Cấu trúc

- `adawhiten_lab/core.py` — mô hình, ứng viên nén, proxy Fisher, selection.
- `benchmarks/bench_adawhiten.py` — 14 bảng benchmark (~140 giây).
- `tests/test_core.py` — 18 test (tính tối ưu của từng phép cắt SVD có
  trọng số kiểm chứng với ứng viên ngẫu nhiên, recon-select rỗng,
  Fisher-select thắng always-whitened dưới shift, oracle chặn trên...).

Nguồn: AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression,
arXiv:2612.28368 (abstract đối chiếu trực tiếp 19/12/2026).
