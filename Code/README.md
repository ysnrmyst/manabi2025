# 機械学習モデル実装ガイド
## テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

---

## 📋 概要

このプロジェクトは、顧客の翌月・翌々月における金融商品の「購入または売却」取引の発生確率を予測する機械学習モデルを構築します。

### 🎯 目的
- 営業活動の効率化
- ゴールベース・アプローチの実現
- ターゲットリスト作成の自動化

### 📊 予測対象
- **予測内容**: 顧客が翌月・翌々月に取引（購入または売却）を行う確率
- **対象チャネル**: 対面取引のみ
- **出力形式**: 確率スコア（0〜100%）

---

## 🚀 Google Colaboratoryでの実行手順

### 1. 環境準備

#### 1.1 Google Driveの準備
1. Google Driveに`MDXQ`フォルダを作成
2. 以下のデータファイルをアップロード：
   - `train.csv` (学習データ)
   - `test.csv` (テストデータ)
   - `適合性判定シート一覧表.csv` (顧客属性)
   - `約定データ一覧表.csv` (取引履歴)
   - `商品リスト.csv` (商品情報)
   - `Nikkei.csv` (外部データ)
   - `月次保有明細/` フォルダ（93ファイル）

#### 1.2 Google Colaboratoryの準備
1. [Google Colaboratory](https://colab.research.google.com/)にアクセス
2. 新しいノートブックを作成
3. 以下のコードを実行してライブラリをインストール：

```python
# 必要なライブラリのインストール
!pip install lightgbm xgboost japanize-matplotlib plotly optuna

# Google Driveのマウント
from google.colab import drive
drive.mount('/content/drive')
```

#### 1.3 日本語フォント設定（重要）
グラフの文字化けを防ぐため、以下の手順で日本語フォントを設定してください：

```python
# 1. font_setup.pyファイルをGoogle Colabにアップロード
# 2. 以下のコードを実行

# 日本語フォント設定スクリプトを実行
with open('font_setup.py', 'r', encoding='utf-8') as f:
    font_code = f.read()

exec(font_code)
```

### 2. 実装手順

#### 2.0 日本語フォント設定（最初に実行）
**ファイル**: `font_setup.py`

```python
# 1. ファイルをGoogle Colabにアップロード
# 2. 以下のコードを実行

with open('font_setup.py', 'r', encoding='utf-8') as f:
    code = f.read()

exec(code)
```

**実行内容**:
- 日本語フォントのインストール
- matplotlibの設定更新
- 日本語表示テスト

#### 2.1 データ探索・基本分析
**ファイル**: `01_data_exploration.py`

```python
# 1. ファイルをGoogle Colabにアップロード
# 2. 以下のコードを実行

# ファイルの内容を読み込み
with open('01_data_exploration.py', 'r', encoding='utf-8') as f:
    code = f.read()

# コードを実行
exec(code)
```

**実行内容**:
- データの基本構造と内容の理解
- 欠損値・異常値の確認
- 目的変数の分布確認
- 特徴量の基本統計量の把握
- 外部データ（Nikkei.csv）の確認

**出力ファイル**:
- `processed_train.csv`
- `processed_test.csv`

#### 2.2 特徴量エンジニアリング
**ファイル**: `02_feature_engineering.py`

```python
# 1. ファイルをGoogle Colabにアップロード
# 2. 以下のコードを実行

with open('02_feature_engineering.py', 'r', encoding='utf-8') as f:
    code = f.read()

exec(code)
```

**実行内容**:
- 基本特徴量の作成（損益率、資産効率など）
- 外部データ（Nikkei.csv）の統合
- 補助データの統合（適合性判定、約定データ）
- 高度特徴量の作成（複合特徴量、統計的特徴量）
- 特徴量の前処理・正規化

**出力ファイル**:
- `features_train.csv` (正規化前)
- `features_test.csv` (正規化前)
- `features_train_scaled.csv` (正規化後)
- `features_test_scaled.csv` (正規化後)
- `target.csv` (目的変数)
- `feature_importance.csv` (特徴量重要度)

#### 2.3 ベースラインモデル構築
**ファイル**: `03_baseline_model.py`

```python
# 1. ファイルをGoogle Colabにアップロード
# 2. 以下のコードを実行

with open('03_baseline_model.py', 'r', encoding='utf-8') as f:
    code = f.read()

exec(code)
```

**実行内容**:
- 複数のベースラインモデルの構築
  - ロジスティック回帰
  - ランダムフォレスト
  - LightGBM
  - XGBoost
- モデル性能の比較
- 特徴量重要度の分析
- 予測確率の分布確認
- 閾値設定機能の実装

**出力ファイル**:
- `model_performance_comparison.csv`
- `threshold_analysis.csv`
- `test_predictions.csv`
- `best_model_feature_importance.csv`

---

## 📁 ファイル構成

```
Code/
├── README.md                    # このファイル
├── font_setup.py               # 日本語フォント設定
├── 01_data_exploration.py      # データ探索・基本分析
├── 02_feature_engineering.py   # 特徴量エンジニアリング
└── 03_baseline_model.py        # ベースラインモデル構築
```

---

## 🔧 実行時の注意点

### 1. データパス
- すべてのスクリプトで`base_dir = '/content/drive/MyDrive/MDXQ/'`を使用
- Google Driveの`MDXQ`フォルダにデータファイルを配置

### 2. ライブラリの依存関係
- 各スクリプトは前のスクリプトの出力ファイルに依存
- 順番に実行する必要があります

### 3. 実行時間
- **01_data_exploration.py**: 約5-10分
- **02_feature_engineering.py**: 約10-15分
- **03_baseline_model.py**: 約15-20分

### 4. メモリ使用量
- 大規模データセットの場合、Colabのメモリ制限に注意
- 必要に応じてデータのサンプリングを検討

---

## 📊 期待される結果

### 1. モデル性能
- **目標**: AUC > 0.7, Precision > 0.7, Recall > 0.7
- **ベースライン**: 複数モデルの性能比較
- **最適化**: ハイパーパラメータチューニング

### 2. 特徴量重要度
- 資産関連特徴量の重要度
- 投資方針の影響度
- 外部データ（Nikkei）の効果

### 3. 閾値設定
- 業務要件に応じた最適閾値の提案
- 精度と効率性のトレードオフ分析

---

## 🚨 トラブルシューティング

### 1. ファイルが見つからないエラー
```python
# エラー: FileNotFoundError
# 解決策: Google Driveのパスを確認
print(os.listdir('/content/drive/MyDrive/MDXQ/'))
```

### 2. メモリ不足エラー
```python
# エラー: MemoryError
# 解決策: データのサンプリング
train_df = train_df.sample(n=10000, random_state=42)
```

### 3. ライブラリのインストールエラー
```python
# エラー: ModuleNotFoundError
# 解決策: ライブラリの再インストール
!pip install --upgrade lightgbm xgboost
```

### 4. 日本語表示の問題
```python
# エラー: グラフの見出しや凡例が文字化け
# 解決策: font_setup.pyを最初に実行
with open('font_setup.py', 'r', encoding='utf-8') as f:
    code = f.read()
exec(code)

# または、手動でフォント設定
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['IPAexGothic', 'Hiragino Sans', 'Yu Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
```

---

## 📈 次のステップ

### 1. ハイパーパラメータチューニング
- Optunaを使用した自動チューニング
- グリッドサーチ・ランダムサーチ

### 2. アンサンブル手法
- 複数モデルの組み合わせ
- 重み付け最適化

### 3. モデル解釈
- SHAP値による説明
- 特徴量の詳細分析

### 4. 本番環境への展開
- モデルの保存・読み込み
- API化・Webアプリケーション化

---

## 📞 サポート

### よくある質問

**Q: データファイルが見つかりません**
A: Google Driveの`MDXQ`フォルダに正しくアップロードされているか確認してください。

**Q: 実行時間が長すぎます**
A: データのサンプリングや、より軽量なモデルを使用してください。

**Q: 結果が期待と異なります**
A: データの前処理や特徴量エンジニアリングを見直してください。

### 技術サポート
- エラーメッセージの詳細を確認
- データの品質チェック
- モデルの性能分析

---

**作成日**: 2024年
**作成者**: AIモデル構築チーム
**更新日**: 2024年
