# cuda_block_solver.cu

## 目的

`cuda_block_solver.cu` は `cuda-bundle-adjustment` の GPU kernel 群と、Schur complement 前後で使う Thrust ベースの補助処理をまとめた source です。SLAM 本体から見て、CUDA BA の実計算をどこで担っているかを追いやすくするための sidecar として扱います。

## 対象範囲

- 対象 source: `slam-core/3rd/cuda-bundle-adjustment/src/cuda_block_solver.cu`
- 主な責務: active error 計算、Schur complement 構築、行列並べ替え、pose / landmark 更新
- 関連 entry point: `computeActiveErrors*`、`computeChiSquares*`、`computeBschure`、`computeHschure`、`schurComplementPost`

## 現状

3変数の場合はカメラごとに `Δcx, Δcy, Δf` を持ち、`fx` と `fy` に同じ画素数 `Δf` を加える。水平・垂直方向の投影の微分を同じ列に格納し、焦点距離の差を維持する。GPU での試行とホストへの結果反映には同じ関数を使う。

単眼観測で内部パラメータを推定するときは、カメラごとの共通変数を姿勢と同じ大きさのブロックに格納する。`camera_calibration.cuh` は主点と焦点距離を画素単位で、魚眼レンズの歪み係数を 0.001 単位で更新する。前者は `cx, cy, fx, fy`、後者は `k1, k2, k3, k4` の順に並べ、使わない列のヤコビアンはゼロとする。焦点距離の微分には現在の歪みを、歪みの微分には現在の焦点距離を使う。取付姿勢は固定する。

機体姿勢、ランドマークとの交差項のほか、主点・焦点距離と歪み係数の交差項も同じ観測から加算する。元の内部パラメータと累積補正量を分けておき、LM 法の試行を棄却したときも復元済みの補正量から各観測の投影条件を再計算する。元の歪み係数がすべてゼロの観測は従来のピンホールモデルのまま扱う。

相対姿勢の予測値は `T_from * inverse(T_to)` で求める。両端の姿勢は左から更新するため、予測値を `(R, t)` とすると、並進残差のヤコビアンは始点が `[-[t]×, I]`、終点が `[0, -R]` となる。各頂点の絶対位置に微小な差を加える数値微分では、原点から離れると単精度の丸めで差が消える。解析式は相対姿勢から直接計算する。

回転残差は計測と予測の差を表す単位四元数 `(v, w)` のベクトル部の2倍とする。平面拘束 `0x1c` ではヨー角の差を使う。予測または計測の前方軸を水平面へ投影した長さの二乗が機械イプシロン以下なら、方位を安定して求められない。ヨー角の残差と微分をともにゼロにし、XY並進の拘束を維持する。

可動頂点間の非対角ブロックは、頂点番号の小さい側のヤコビアンを左に置き、`J_iᵀ W J_j` を列優先で格納する。行列全体が対称でも各非対角ブロックは一般に非対称となる。通常の加算と固定小数点での加算で同じ格納位置を使う。

`tests/test_relative_pose_priors.cpp` は倍精度の中心差分で正規行列と右辺を独立に求め、GPUで組み立てた値と照合する。原点付近と40 m移動した座標系、2通りの辺の向き、全自由度・平面・接地の各拘束、通常・固定小数点の各加算を検査する。前方軸が鉛直になる場合は、XY並進だけを使った場合と正規行列・右辺・誤差の二乗和が一致することも検査する。`tests/test_pose_dof_mask.cpp` ではヨー角がゼロでない姿勢を1反復で水平に近づけることを確認する。

`pose_constraints.cuh` は世界座標の位置とZYXオイラー角の増分を、逆姿勢の左側から掛ける微小変換へ変換する行列 B を作る。固定成分の列は0とする。減衰項を加えた後に各ブロックを Bᵢᵀ Hᵢⱼ Bⱼ、右辺を Bᵢᵀ bᵢ に変換し、固定成分だけ単位対角を置く。解を元の座標に戻してランドマークの逆代入と利得計算に使う。試行姿勢は固定成分を初期値に保つ座標系で構成し、残差評価前に反映する。

- CUDA kernel と host helper が同じ translation unit にあり、Thrust の `exclusive_scan` / `sort` / `gather` もこの file で呼びます。
- `slam-core` 側 wrapper は solve 入口で `cudaSetDevice(0)` を呼びますが、Jetson AGX Thor のように driver / runtime の device context が不安定な host では、Thrust 側の host function でも thread-local device を握り直さないと `cudaErrorInvalidDevice` へ落ちることがあります。
- reprojection edge の Jacobian は、従来の「post-extrinsics な `Xc` だけを見る近似式」から、per-edge extrinsics `R_ext` / `t_ext` を chain rule へ入れた正確な式へ更新しています。
- `constructQuadraticFormKernel()` では `Xc = R_ext * Xc_body + t_ext` の逆変換から `Xc_body` を復元し、pose / landmark の両 Jacobian を `computeJacobiansExact()` で組み立てます。
- joint extrinsics solve では `constructQuadraticFormKernel()` が ext diagonal (`Je^TΩJe`) や ext-landmark (`Je^TΩJl`) だけでなく、direct pose-ext block (`Jp^TΩJe`) も `HscDirect` へ積みます。これを `computeHschure()` の初期値として使い、Schur term だけでは表現できない同一 edge 内の body-ext coupling を落とさないようにします。
- `findHschureMulBlockIndicesKernel()` は、各 landmark column 内の `Hpl` row-slot pair を列挙して `computeHschureKernel()` 用の `mulBlockIds` を作ります。`Hsc` 側は unique Schur row pair へ dedup される一方、`Hpl` は multi-camera / joint-ext edge で同一 row pair の slot が複数残るため、`Hsc_.nmulBlocks()` をそのまま容量に使うと `mulBlockIds` が不足します。
- relative pose prior は pose vertex の `pose-from-world` 状態 `V_from` / `V_to` から、Rust ABI と同じ world-from relative `Z = V_from * inverse(V_to)` を予測します。回転は `q_from * conjugate(q_to)`、並進は `t_from - R_pred * t_to` で評価します。
- relative edgeは成分maskをerror、chi2、数値Jacobian、Hessian/gradientへ同じ順序で適用します。x/y/yaw maskでは平面yaw差とtx/tyだけを使い、relative専用Cauchyのcostと微分を同じmasked errorから計算します。
- `solveDiagonalSystem()` は pose または landmark の対角 block 数が `0` の場合、CUDA kernel を起動せず正常終了します。空の対角系は解く要素が無く、grid size `0` の kernel 起動は `cudaErrorInvalidConfiguration` になるためです。
- `twistCSR()` は `size + 1` 要素の exclusive scan に先立ち、row 数 kernel が書かない末尾 sentinel `nnzPerRow[size]` を明示的に `0` へ初期化します。

### findHschureMulBlockIndicesKernel は重複 Hpl slot の転置 pair も発行する

landmark column 内の pair 列挙は上三角 (`j >= i`) だが、同一 `(pose, landmark)` を指す
Hpl slot が複数あるとき、その pair は Hschur の**対角** block へ解決される。
対角 block は `convertBSRToCSR` が 36 要素そのまま写すだけで対称化しないため、
上三角だけでは転置項 `Hpl_invHll[j] * Hpl[i]^T` が落ちて対角 block が減算不足かつ非対称になる。
`i != j && iP1 == iP2` のときだけ転置 pair を追加発行して `m^2` 個に戻す。
非対角は `convertBSRToCSR` が `(r,c)` `(c,r)` 両方へ書くので不要。

重複 slot は multi-camera rig で常態である (実測: 健全 cell で BA 呼び出しの 99%、
全 slot の 10-14%、最大多重度 4)。容量は `hplPairEnumerationUpperBound()` が
`Σ m(m-1)/2` を見込む。詳細は
`slam-core/reports/experiments/cuda-ba-hschur-duplicate-slots-20260822.md`。

## 実装上の判断

- 各可動点で光軸深度の不足が最大の単眼観測を選び、観測カメラの光軸を世界座標に変換する。光軸を `n`、深度の不足を `d`、減衰を含む点のヘッセ行列を `H` とすると、補正量は `d H⁻¹ n / (nᵀ H⁻¹ n)`。Schur補完で計算済みの逆行列を使う。光軸の向きが異なると、補正後も別のカメラで深度が不足することがある。補正後の点で全観測をもう一度調べ、不足が残る場合だけ再度補正する。下限を同時に満たせない配置でも処理時間を抑えるため、各試行での確認は2回に限る。全カメラでの下限は保証しない。

- 姿勢とランドマークで共通の変換カーネルを使い、ヘッセ行列と勾配を一度に固定小数点から変換する。勾配の要素数は対応する正方ブロックの要素数以下なので、起動するスレッド数は行列側の要素数に合わせる。

- 処理時間の計測では、BAのカーネルを投入する既定ストリームの完了を待つ。独立した非同期ストリームの終了は待たない。
- 視覚誤差、相対姿勢誤差、LM法の更新量の評価では、集計先として選んだバッファだけをゼロで初期化する。

- この repo では `prepareCudaThreadContext()` を追加し、Thrust 呼び出しや主要な host 側 CUDA entry point の直前で `cudaSetDevice(0)` を再実行します。
- これは Thor で `parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal` が出る経路を抑えるための局所対策です。
- wrapper 側の prewarm と重複して見えても、submodule 内の host helper が別のタイミングで実行される以上、この file 側でも context を明示する方を優先します。
- multi-camera rig では camera optical frame への extrinsics が edge ごとに異なるため、Jacobian で `R_ext` を落とす近似は pose 更新方向を歪めます。ここでは投影 Jacobian `J_pi` に対して `J_pi * R_ext * R_body` を明示し、pose 回転成分も `[-Xc_body×]` を使って exact に計算します。
- stereo の 3 residual 版も同じ方針でそろえ、右画像の `bf` 項だけを別扱いした projection Jacobian を `J_pi_ext` 経由で伝播させます。
- `computeHschure()` は毎回 `Hpp` で対角を上書きする前に `HscDirect` を device-to-device copy し、direct pose-ext block を保持したまま Schur complement を加算します。これにより ext を `verticesP_` へ昇格した joint pathでも `factorize failed` に落ちにくい正常な法方程式を構成します。
- `findHschureMulBlockIndices()` は、呼び出し側で確保された `mulBlockIds` の容量を kernel へ渡し、overflow 時は範囲外書き込みではなく `std::runtime_error` で停止します。これは `TRIORB_DISABLE_LIDAR=1` の旧経路で point cloud が残存した際、`findHschureMulBlockIndicesKernel` が `mulBlockIds[pos]` へ範囲外書き込みしていた問題への直接対策です。
- `buildHplStructure()` と `findHschureMulBlockIndices()` の sort comparator は、duplicate slot を含む Schur 構造を `(col,row,edgeId)` / `(row,col,hplPairSlot)` の total order で並べます。`stable_sort` だけに依存すると、atomic prefix や入力 edge 列の同値キー順が solver 内部の slot 配置へ残るため、deterministic accumulation を有効にしても Local BA / Full BA の更新が微小に分岐し得ます。
- relative pose prior の通常誤差と数値 Jacobian 用の摂動誤差は同じ world-from relative 式を使います。両 endpoint が active の場合も、各 endpoint の摂動に対して同一 residual を差分評価し、cross block を整合した Jacobian から構成します。
- all-6/no-kernel/weight 1はlegacy演算式を独立分岐で維持し、既存loop/LiDAR relative edgeの順序と数値を変えません。
- pose / landmark のどちらか一方が空でも BA 全体は成立し得るため、`solveDiagonalSystem()` の各 overload が自身の block 数だけを確認します。非空系の block / grid 計算と kernel 起動順は変更しません。
- CSR row pointer の終端値を得るため scan の入力は `size + 1` 要素を維持し、末尾だけを CUDA error 検査付きの `cudaMemset` で初期化します。row ごとの非零要素数と並べ替え順は変更しません。

## 目標

- Jetson Orin / Thor を含む複数世代の Jetson で、CUDA BA の host helper が device ordinal 不整合で落ちない状態を保つ。
- CUDA kernel 自体の問題と、host 側 CUDA context の問題を切り分けやすくする。
- per-edge extrinsics を持つ multi-camera BA でも、CPU 側実装と同じ Jacobian 定義で正しい update 方向を保つ。
- LiDAR 無効化漏れや future の bad input が入っても、Schur multiply index の容量不整合を GPU memory corruption へ発展させず、診断可能な overflow failure として扱う。
- deterministic accumulation と組み合わせたときに、duplicate Schur slot の列挙順や Thrust の同値キー処理へ依存しない kernel / solver レベルの再現性を保つ。
- 空の pose / landmark 対角系を含む問題でも不正な CUDA kernel 構成を起動せず、compute-sanitizer で CUDA API error を出さない。
- ordered sparse solve の CSR 変換で未初期化 device memory を scan せず、compute-sanitizer initcheck で未初期化値の伝播を出さない。

## 関連

- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_block_solver.cu`
- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_bundle_adjustment.cpp`
- `slam-core/3rd/cuda-bundle-adjustment/src/cuda_bundle_adjustment.md`
- `slam-core/src/triorb_slam_pipeline/src/gpu/cuda_bundle_adjustment_wrapper.cpp`
