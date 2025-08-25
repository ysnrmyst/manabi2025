# =============================================================================
# Code5 Step5: 最終予測実行
# =============================================================================
# 設計思想: Step4の高度特徴量エンジニアリング結果を活用し、test.csvに対して
# 最終的な予測を実行し、提出用ファイルを生成する
# 目的: 段階的適用戦略による高精度予測の実現
# =============================================================================

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 設定クラス
# =============================================================================

class Config:
    """設定クラス"""
    # データパス
    DATA_PATH = '/content/drive/MyDrive/MDXQ'
    EXPERIMENT_BASE = '/content/drive/MyDrive/MDXQ/experiments'
    
    # ファイル名
    TRAIN_CSV = 'train.csv'
    TEST_CSV = 'test.csv'
    TRANSACTION_CSV = '約定データ一覧表.csv'
    HOLDING_DETAIL_CSV = '月次保有明細'
    SUITABILITY_CSV = '適合性判定シート一覧表.csv'
    PRODUCT_CSV = '商品リスト.csv'
    NIKKEI_CSV = 'Nikkei.csv'
    
    # 中間ファイル名（Step4から継承）
    ADVANCED_FEATURES_PKL = '04_advanced_features.pkl'
    ADVANCED_MODELS_PKL = '04_advanced_models.pkl'
    ADVANCED_TARGETS_PKL = '04_advanced_targets.pkl'
    ADVANCED_SUMMARY_PKL = '04_advanced_summary.pkl'
    
    # 最終予測ファイル名
    FINAL_PREDICTIONS_PKL = '05_final_predictions.pkl'
    FINAL_SUBMISSION_CSV = '05_final_submission.csv'
    FINAL_REPORT_TXT = '05_final_report.txt'
    FINAL_SUMMARY_PKL = '05_final_summary.pkl'
    
    # 予測設定
    PREDICTION_THRESHOLD = 0.5
    ENSEMBLE_WEIGHTS = {
        'purchase': 0.6,
        'sale': 0.4
    }

# =============================================================================
# 実験環境管理
# =============================================================================

def initialize_experiment():
    """実験環境の初期化"""
    print("🔧 実験環境の初期化中...")
    
    # 既存の実験フォルダを検索
    if os.path.exists(Config.EXPERIMENT_BASE):
        experiment_folders = [f for f in os.listdir(Config.EXPERIMENT_BASE) 
                            if os.path.isdir(os.path.join(Config.EXPERIMENT_BASE, f))]
        if experiment_folders:
            # 最新の実験フォルダを使用
            latest_folder = sorted(experiment_folders)[-1]
            experiment_path = os.path.join(Config.EXPERIMENT_BASE, latest_folder)
            print(f"📁 既存の実験フォルダを使用: {experiment_path}")
        else:
            # 新しい実験フォルダを作成
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            experiment_path = os.path.join(Config.EXPERIMENT_BASE, timestamp)
            os.makedirs(experiment_path, exist_ok=True)
            print(f"📁 新しい実験フォルダを作成: {experiment_path}")
    else:
        # 実験ベースフォルダを作成
        os.makedirs(Config.EXPERIMENT_BASE, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_path = os.path.join(Config.EXPERIMENT_BASE, timestamp)
        os.makedirs(experiment_path, exist_ok=True)
        print(f"📁 新しい実験フォルダを作成: {experiment_path}")
    
    print(f"✅ 実験環境初期化完了: {experiment_path}")
    return experiment_path

def print_experiment_header(title, success=True):
    """実験ヘッダーの表示"""
    print("=" * 80)
    print(f"🚀 {title}")
    print("=" * 80)
    print(f"📅 開始時刻: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')}")
    print()

def print_experiment_footer(title, success=True):
    """実験フッターの表示"""
    status = "成功" if success else "失敗"
    print()
    print("=" * 80)
    print(f"{'✅' if success else '❌'} {title} {status}")
    print("=" * 80)
    print(f"📅 終了時刻: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')}")

# =============================================================================
# Step4結果ローダー
# =============================================================================

class Step4ResultLoader:
    """Step4結果ローダー"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def load_step4_results(self):
        """Step4の結果をロード"""
        print("📂 Step4結果のロード中...")
        
        try:
            # 高度特徴量のロード
            features_path = os.path.join(self.experiment_path, Config.ADVANCED_FEATURES_PKL)
            if os.path.exists(features_path):
                features_df = pd.read_pickle(features_path)
                print(f"✅ 高度特徴量ロード: {features_df.shape}")
            else:
                print("❌ 高度特徴量ファイルが見つかりません")
                return None
            
            # 高度モデルのロード
            models_path = os.path.join(self.experiment_path, Config.ADVANCED_MODELS_PKL)
            if os.path.exists(models_path):
                with open(models_path, 'rb') as f:
                    models = pickle.load(f)
                print(f"✅ 高度モデルロード: {len(models)}個")
            else:
                print("❌ 高度モデルファイルが見つかりません")
                return None
            
            # 目的変数のロード
            targets_path = os.path.join(self.experiment_path, Config.ADVANCED_TARGETS_PKL)
            if os.path.exists(targets_path):
                targets_df = pd.read_pickle(targets_path)
                print(f"✅ 目的変数ロード: {targets_df.shape}")
            else:
                targets_df = pd.DataFrame()
                print("⚠️ 目的変数ファイルが見つからないため、空のDataFrameを使用")
            
            # サマリーのロード
            summary_path = os.path.join(self.experiment_path, Config.ADVANCED_SUMMARY_PKL)
            if os.path.exists(summary_path):
                with open(summary_path, 'rb') as f:
                    summary = pickle.load(f)
                print(f"✅ サマリーロード完了")
            else:
                summary = {}
                print("⚠️ サマリーファイルが見つからないため、空の辞書を使用")
            
            return {
                'features': features_df,
                'models': models,
                'targets': targets_df,
                'summary': summary
            }
            
        except Exception as e:
            print(f"❌ Step4結果ロードエラー: {e}")
            return None

# =============================================================================
# 最終予測エンジン
# =============================================================================

class FinalPredictionEngine:
    """最終予測エンジン"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def execute_final_predictions(self, step4_results):
        """最終予測の実行"""
        print("🎯 最終予測の実行中...")
        
        try:
            features_df = step4_results['features']
            models = step4_results['models']
            
            # testデータの抽出
            test_features = features_df[features_df['period'] == 'test'].copy()
            
            if test_features.empty:
                print("❌ testデータが見つかりません")
                return None
            
            print(f"📊 testデータ抽出: {test_features.shape}")
            
            # 予測の実行
            predictions = self._generate_predictions(test_features, models)
            
            if predictions is None:
                print("❌ 予測生成に失敗しました")
                return None
            
            # 予測結果の後処理
            final_predictions = self._post_process_predictions(predictions, test_features)
            
            print(f"✅ 最終予測完了: {final_predictions.shape}")
            return final_predictions
            
        except Exception as e:
            print(f"❌ 最終予測エラー: {e}")
            import traceback
            print(f"詳細エラー情報:")
            print(traceback.format_exc())
            return None
    
    def _generate_predictions(self, test_features, models):
        """予測の生成"""
        print("🔮 予測生成中...")
        
        predictions = {}
        
        # 各モデルで予測を実行
        for model_name, model_result in models.items():
            print(f"  🔧 {model_name}モデルで予測中...")
            
            try:
                # 特徴量の準備
                feature_names = model_result.get('feature_names', [])
                if not feature_names:
                    print(f"    ⚠️ {model_name}モデルの特徴量名が見つかりません")
                    continue
                
                # 利用可能な特徴量を確認
                available_features = [f for f in feature_names if f in test_features.columns]
                missing_features = [f for f in feature_names if f not in test_features.columns]
                
                if missing_features:
                    print(f"    ⚠️ 不足している特徴量: {len(missing_features)}個")
                    print(f"      - 不足: {missing_features[:5]}...")
                
                if not available_features:
                    print(f"    ❌ 利用可能な特徴量がありません")
                    continue
                
                # 特徴量データの準備
                X_test = test_features[available_features].copy()
                
                # 数値以外の列を除外
                X_test = X_test.select_dtypes(include=[np.number])
                
                if X_test.empty:
                    print(f"    ❌ 数値特徴量がありません")
                    continue
                
                # 無限大値と異常値の処理
                X_test = X_test.replace([np.inf, -np.inf], np.nan)
                X_test = X_test.fillna(0)
                
                # 異常に大きな値のクリッピング
                for col in X_test.columns:
                    if X_test[col].dtype in ['float64', 'int64']:
                        q99 = X_test[col].quantile(0.99)
                        q01 = X_test[col].quantile(0.01)
                        X_test[col] = X_test[col].clip(lower=q01, upper=q99)
                
                print(f"    - 特徴量数: {X_test.shape[1]}")
                print(f"    - データサイズ: {X_test.shape}")
                
                # スケーラーの適用
                scaler = model_result.get('scaler')
                if scaler is not None:
                    X_test_scaled = scaler.transform(X_test)
                else:
                    X_test_scaled = X_test
                
                # モデルで予測
                model = model_result.get('model')
                if model is not None:
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                    
                    # 最適閾値の適用
                    optimal_threshold = model_result.get('optimal_threshold', Config.PREDICTION_THRESHOLD)
                    y_pred = (y_pred_proba >= optimal_threshold).astype(int)
                    
                    predictions[model_name] = {
                        'proba': y_pred_proba,
                        'pred': y_pred,
                        'threshold': optimal_threshold
                    }
                    
                    print(f"    ✅ 予測完了: 正例率 = {y_pred.mean():.3f}")
                else:
                    print(f"    ❌ モデルが見つかりません")
                    
            except Exception as e:
                print(f"    ❌ {model_name}モデル予測エラー: {e}")
                continue
        
        if not predictions:
            print("❌ 有効な予測結果がありません")
            return None
        
        print(f"✅ 予測生成完了: {len(predictions)}個のモデル")
        return predictions
    
    def _post_process_predictions(self, predictions, test_features):
        """予測結果の後処理"""
        print("🔧 予測結果の後処理中...")
        
        # 基本情報の抽出
        result_df = test_features[['instruction_id', 'customer_id', 'base_date']].copy()
        
        # 各モデルの予測確率を追加
        for model_name, pred_result in predictions.items():
            result_df[f'{model_name}_proba'] = pred_result['proba']
            result_df[f'{model_name}_pred'] = pred_result['pred']
        
        # アンサンブル予測の計算
        if len(predictions) > 1:
            ensemble_proba = self._calculate_ensemble_prediction(predictions)
            result_df['ensemble_proba'] = ensemble_proba
            result_df['ensemble_pred'] = (ensemble_proba >= Config.PREDICTION_THRESHOLD).astype(int)
        
        # 最終予測の決定
        result_df['final_prediction'] = self._determine_final_prediction(result_df, predictions)
        
        print(f"✅ 後処理完了: {result_df.shape}")
        return result_df
    
    def _calculate_ensemble_prediction(self, predictions):
        """アンサンブル予測の計算"""
        # 重み付き平均によるアンサンブル
        ensemble_proba = np.zeros(len(next(iter(predictions.values()))['proba']))
        total_weight = 0
        
        for model_name, pred_result in predictions.items():
            weight = Config.ENSEMBLE_WEIGHTS.get(model_name, 1.0)
            ensemble_proba += weight * pred_result['proba']
            total_weight += weight
        
        if total_weight > 0:
            ensemble_proba /= total_weight
        
        return ensemble_proba
    
    def _determine_final_prediction(self, result_df, predictions):
        """最終予測の決定"""
        # アンサンブル予測がある場合はそれを使用
        if 'ensemble_pred' in result_df.columns:
            return result_df['ensemble_pred']
        
        # 単一モデルの場合はその予測を使用
        model_names = list(predictions.keys())
        if model_names:
            return result_df[f'{model_names[0]}_pred']
        
        # デフォルト: 全て0
        return np.zeros(len(result_df))

# =============================================================================
# 提出ファイル生成器
# =============================================================================

class SubmissionFileGenerator:
    """提出ファイル生成器"""
    
    def __init__(self, experiment_path):
        self.experiment_path = experiment_path
    
    def generate_submission_files(self, final_predictions, step4_results):
        """提出ファイルの生成"""
        print("📄 提出ファイルの生成中...")
        
        try:
            # 1. 予測結果の保存
            predictions_path = os.path.join(self.experiment_path, Config.FINAL_PREDICTIONS_PKL)
            final_predictions.to_pickle(predictions_path)
            print(f"✅ 予測結果保存: {predictions_path}")
            
            # 2. 提出用CSVファイルの生成
            submission_df = self._create_submission_csv(final_predictions)
            submission_path = os.path.join(self.experiment_path, Config.FINAL_SUBMISSION_CSV)
            submission_df.to_csv(submission_path, index=False, encoding='utf-8-sig')
            print(f"✅ 提出用CSV保存: {submission_path}")
            
            # 3. 最終レポートの生成
            self._create_final_report(final_predictions, step4_results)
            
            # 4. 最終サマリーの生成
            final_summary = self._create_final_summary(final_predictions, step4_results)
            summary_path = os.path.join(self.experiment_path, Config.FINAL_SUMMARY_PKL)
            with open(summary_path, 'wb') as f:
                pickle.dump(final_summary, f)
            print(f"✅ 最終サマリー保存: {summary_path}")
            
            return True
            
        except Exception as e:
            print(f"❌ 提出ファイル生成エラー: {e}")
            return False
    
    def _create_submission_csv(self, final_predictions):
        """提出用CSVファイルの作成"""
        print("📊 提出用CSVファイルの作成中...")
        
        # 基本情報の抽出
        submission_data = []
        
        for _, row in final_predictions.iterrows():
            customer_id = row['customer_id']
            base_date = row['base_date']
            final_pred = row['final_prediction']
            
            # 基準年月を文字列形式に変換
            if isinstance(base_date, pd.Timestamp):
                base_date_str = base_date.strftime('%Y-%m')
            else:
                base_date_str = str(base_date)[:7]  # YYYY-MM形式
            
            submission_data.append({
                '顧客ID': customer_id,
                '基準年月': base_date_str,
                '予測値': final_pred
            })
        
        submission_df = pd.DataFrame(submission_data)
        
        # 重複の除去（同じ顧客ID・基準年月の組み合わせがある場合）
        submission_df = submission_df.drop_duplicates(subset=['顧客ID', '基準年月'])
        
        print(f"✅ 提出用CSV作成完了: {submission_df.shape}")
        print(f"  - 予測値の分布:")
        print(f"    * 0: {(submission_df['予測値'] == 0).sum()}件")
        print(f"    * 1: {(submission_df['予測値'] == 1).sum()}件")
        
        return submission_df
    
    def _create_final_report(self, final_predictions, step4_results):
        """最終レポートの作成"""
        print("📝 最終レポートの作成中...")
        
        report_content = []
        report_content.append("=" * 80)
        report_content.append("Code5 Step5: 最終予測実行 レポート")
        report_content.append("=" * 80)
        report_content.append(f"📅 作成日時: {datetime.now().strftime('%Y年%m月%d日 %H時%M分%S秒 (JST)')}")
        report_content.append("")
        
        # 1. 実行概要
        report_content.append("## 1. 実行概要")
        report_content.append("")
        report_content.append("### 1.1 最終予測戦略")
        report_content.append("- Step4の高度特徴量エンジニアリング結果を活用")
        report_content.append("- 段階的適用戦略による高精度予測")
        report_content.append("- アンサンブル予測による予測精度の向上")
        report_content.append("")
        
        # 2. 予測結果統計
        report_content.append("## 2. 予測結果統計")
        report_content.append("")
        report_content.append("### 2.1 基本統計")
        report_content.append(f"**予測対象データ**:")
        report_content.append(f"- 総件数: {len(final_predictions):,}件")
        report_content.append(f"- 顧客数: {final_predictions['customer_id'].nunique():,}件")
        report_content.append(f"- 基準年月数: {final_predictions['base_date'].nunique():,}件")
        report_content.append("")
        
        # 3. 予測値の分布
        report_content.append("## 3. 予測値の分布")
        report_content.append("")
        final_pred_counts = final_predictions['final_prediction'].value_counts().sort_index()
        for pred_value, count in final_pred_counts.items():
            percentage = count / len(final_predictions) * 100
            report_content.append(f"**予測値 {pred_value}**: {count:,}件 ({percentage:.1f}%)")
        report_content.append("")
        
        # 4. モデル別予測結果
        report_content.append("## 4. モデル別予測結果")
        report_content.append("")
        
        # 予測確率列を抽出
        proba_columns = [col for col in final_predictions.columns if col.endswith('_proba')]
        for proba_col in proba_columns:
            model_name = proba_col.replace('_proba', '')
            proba_values = final_predictions[proba_col]
            
            report_content.append(f"### 4.1 {model_name}モデル")
            report_content.append(f"- 平均予測確率: {proba_values.mean():.4f}")
            report_content.append(f"- 予測確率の標準偏差: {proba_values.std():.4f}")
            report_content.append(f"- 最小予測確率: {proba_values.min():.4f}")
            report_content.append(f"- 最大予測確率: {proba_values.max():.4f}")
            report_content.append("")
        
        # 5. 技術仕様
        report_content.append("## 5. 技術仕様")
        report_content.append("")
        report_content.append("### 5.1 予測アルゴリズム")
        report_content.append("- ロジスティック回帰ベースの予測")
        report_content.append("- 特徴量の標準化による前処理")
        report_content.append("- 最適閾値による予測値の決定")
        report_content.append("")
        
        # 6. 提出ファイル情報
        report_content.append("## 6. 提出ファイル情報")
        report_content.append("")
        report_content.append("### 6.1 生成されたファイル")
        report_content.append(f"- 予測結果: {Config.FINAL_PREDICTIONS_PKL}")
        report_content.append(f"- 提出用CSV: {Config.FINAL_SUBMISSION_CSV}")
        report_content.append(f"- 最終レポート: {Config.FINAL_REPORT_TXT}")
        report_content.append(f"- 最終サマリー: {Config.FINAL_SUMMARY_PKL}")
        report_content.append("")
        
        # 7. 次のステップ
        report_content.append("## 7. 次のステップ")
        report_content.append("")
        report_content.append("### 7.1 予測精度の評価")
        report_content.append("- 実際の結果との比較")
        report_content.append("- モデル性能の検証")
        report_content.append("- 特徴量重要度の分析")
        report_content.append("")
        report_content.append("### 7.2 モデルの改善")
        report_content.append("- ハイパーパラメータの調整")
        report_content.append("- 新しい特徴量の追加")
        report_content.append("- アンサンブル手法の改良")
        
        # レポートの保存
        report_path = os.path.join(self.experiment_path, Config.FINAL_REPORT_TXT)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_content))
        
        print(f"✅ 最終レポート保存: {report_path}")
    
    def _create_final_summary(self, final_predictions, step4_results):
        """最終サマリーの作成"""
        summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'step': 'Step5_Final_Prediction',
            'prediction_overview': {
                'total_predictions': len(final_predictions),
                'unique_customers': final_predictions['customer_id'].nunique(),
                'unique_dates': final_predictions['base_date'].nunique(),
                'prediction_distribution': final_predictions['final_prediction'].value_counts().to_dict()
            },
            'model_performance': {},
            'file_generated': {
                'predictions_pkl': Config.FINAL_PREDICTIONS_PKL,
                'submission_csv': Config.FINAL_SUBMISSION_CSV,
                'final_report_txt': Config.FINAL_REPORT_TXT,
                'final_summary_pkl': Config.FINAL_SUMMARY_PKL
            }
        }
        
        # モデル性能の記録（Step4から継承）
        if 'summary' in step4_results and 'model_performance' in step4_results['summary']:
            summary['model_performance'] = step4_results['summary']['model_performance']
        
        return summary

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print_experiment_header("Step5: 最終予測実行")
    
    try:
        # 1. 実験環境の初期化
        experiment_path = initialize_experiment()
        
        # 2. Step4結果のロード
        step4_loader = Step4ResultLoader(experiment_path)
        step4_results = step4_loader.load_step4_results()
        
        if step4_results is None:
            raise ValueError("Step4結果のロードに失敗しました")
        
        # 3. 最終予測の実行
        prediction_engine = FinalPredictionEngine(experiment_path)
        final_predictions = prediction_engine.execute_final_predictions(step4_results)
        
        if final_predictions is None:
            raise ValueError("最終予測の実行に失敗しました")
        
        # 4. 提出ファイルの生成
        submission_generator = SubmissionFileGenerator(experiment_path)
        generation_success = submission_generator.generate_submission_files(final_predictions, step4_results)
        
        if not generation_success:
            raise ValueError("提出ファイルの生成に失敗しました")
        
        # 5. 最終結果の表示
        print("\n" + "=" * 80)
        print("🎉 Code5 最終予測完了!")
        print("=" * 80)
        
        print(f"\n📊 予測結果サマリー:")
        print(f"  - 予測対象件数: {len(final_predictions):,}件")
        print(f"  - 予測値0: {(final_predictions['final_prediction'] == 0).sum():,}件")
        print(f"  - 予測値1: {(final_predictions['final_prediction'] == 1).sum():,}件")
        
        print(f"\n📁 生成されたファイル:")
        print(f"  - 予測結果: {Config.FINAL_PREDICTIONS_PKL}")
        print(f"  - 提出用CSV: {Config.FINAL_SUBMISSION_CSV}")
        print(f"  - 最終レポート: {Config.FINAL_REPORT_TXT}")
        print(f"  - 最終サマリー: {Config.FINAL_SUMMARY_PKL}")
        
        print(f"\n🚀 次のステップ:")
        print(f"  - 提出用CSVファイルの確認")
        print(f"  - 予測精度の評価")
        print(f"  - モデルの改善検討")
        
        print_experiment_footer("Step5: 最終予測実行", True)
        
    except Exception as e:
        print(f"❌ Step5実行エラー: {e}")
        print_experiment_footer("Step5: 最終予測実行", False)
        raise

if __name__ == "__main__":
    main()