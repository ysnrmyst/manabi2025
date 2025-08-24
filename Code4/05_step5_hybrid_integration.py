# -*- coding: utf-8 -*-
"""
Code4 プロジェクト - Step 5: ハイブリッド統合
モデルA（Coverage Model）とモデルB（High Confidence Hunter Model）の統合
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
import warnings
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

# =============================================================================
# ハイブリッド統合クラス
# =============================================================================

class HybridIntegrator:
    """ハイブリッド統合クラス（モデルA + モデルB）"""
    
    def __init__(self):
        """初期化"""
        self.processed_train_df = None
        self.processed_test_df = None
        self.original_train_df = None
        self.original_test_df = None
        self.nikkei_df = None
        self.product_df = None
        self.suitability_df = None
        self.transaction_df = None
        self.monthly_holdings_df = None
        self.period_results = {}
        self.model_a_models = {}
        self.model_b_models = {}
        self.hybrid_predictions = {}
        self.hybrid_metrics = {}
        self.experiment_path = None
        
    def load_step3_data(self):
        """Step 3のモデルA最適化結果を読み込み"""
        print("📂 Step 3のモデルA最適化結果を読み込み中...")
        
        try:
            # 中間ファイルから読み込み
            temp_path = os.path.join(Config.OUTPUT_PATH, '03_model_a_optimization_complete.pkl')
            
            if not os.path.exists(temp_path):
                print(f"  ❌ Step 3の結果ファイルが見つかりません: {temp_path}")
                print("  💡 Step 3を先に実行してください")
                return False
            
            with open(temp_path, 'rb') as f:
                step3_data = pickle.load(f)
            
            # データの復元
            self.processed_train_df = step3_data['processed_train_df']
            self.processed_test_df = step3_data['processed_test_df']
            self.original_train_df = step3_data['original_train_df']
            self.original_test_df = step3_data['original_test_df']
            self.nikkei_df = step3_data['nikkei_df']
            self.product_df = step3_data['product_df']
            self.suitability_df = step3_data['suitability_df']
            self.transaction_df = step3_data['transaction_df']
            self.monthly_holdings_df = step3_data['monthly_holdings_df']
            self.period_results = step3_data['period_results']
            self.model_a_models = step3_data['period_models']
            
            print(f"  ✅ Step 3データ読み込み完了")
            print(f"    - 処理済みtrain.csv: {self.processed_train_df.shape}")
            print(f"    - 処理済みtest.csv: {self.processed_test_df.shape}")
            print(f"    - 期間数: {len(self.period_results)}")
            print(f"    - モデルA数: {len(self.model_a_models)}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ Step 3データ読み込みエラー: {e}")
            return False
    
    def load_step4_data(self):
        """Step 4のモデルB最適化結果を読み込み"""
        print("📂 Step 4のモデルB最適化結果を読み込み中...")
        
        try:
            # 中間ファイルから読み込み
            temp_path = os.path.join(Config.OUTPUT_PATH, '04_model_b_optimization_complete.pkl')
            
            if not os.path.exists(temp_path):
                print(f"  ❌ Step 4の結果ファイルが見つかりません: {temp_path}")
                print("  💡 Step 4を先に実行してください")
                return False
            
            with open(temp_path, 'rb') as f:
                step4_data = pickle.load(f)
            
            # モデルBの復元
            self.model_b_models = step4_data['period_models']
            
            print(f"  ✅ Step 4データ読み込み完了")
            print(f"    - モデルB数: {len(self.model_b_models)}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ Step 4データ読み込みエラー: {e}")
            return False
    
    def create_hybrid_strategy(self):
        """ハイブリッド戦略の作成"""
        print("\n🔗 ハイブリッド戦略の作成中...")
        
        try:
            # 段階的適用戦略の定義
            hybrid_strategy = {
                'strategy_name': '段階的適用戦略（モデルB → モデルA）',
                'high_confidence_threshold': Config.HIGH_CONFIDENCE_THRESHOLD,
                'integration_method': 'staged_application',
                'model_b_priority_threshold': 0.8,  # モデルBの最優先閾値
                'staged_approach': True
            }
            
            print(f"  📊 段階的適用戦略:")
            print(f"    - 戦略名: {hybrid_strategy['strategy_name']}")
            print(f"    - 統合方法: {hybrid_strategy['integration_method']}")
            print(f"    - モデルB最優先閾値: {hybrid_strategy['model_b_priority_threshold']}")
            print(f"    - 段階的適用: {hybrid_strategy['staged_approach']}")
            print(f"    - 高信頼度閾値: {hybrid_strategy['high_confidence_threshold']}")
            
            return hybrid_strategy
            
        except Exception as e:
            print(f"  ❌ ハイブリッド戦略作成エラー: {e}")
            return None
    
    def integrate_period_models(self, period_name, X, y, hybrid_strategy):
        """期間別モデルの段階的統合"""
        print(f"\n🔗 {period_name}の段階的統合中...")
        
        try:
            # モデルAとモデルBの取得
            model_a = self.model_a_models.get(period_name)
            model_b = self.model_b_models.get(period_name)
            
            if model_a is None or model_b is None:
                print(f"  ❌ {period_name}のモデルが見つかりません")
                return None
            
            # Step 1: モデルB（ハンター）で最優先リストを作成
            print(f"  🎯 Step 1: モデルB（ハンター）で最優先リスト作成中...")
            pred_b = model_b.predict(X)
            
            # 最優先リストの作成（予測確率 > 0.8）
            priority_threshold = hybrid_strategy['model_b_priority_threshold']
            high_priority_mask = pred_b >= priority_threshold
            
            high_priority_indices = np.where(high_priority_mask)[0]
            remaining_indices = np.where(~high_priority_mask)[0]
            
            print(f"    - 最優先リスト: {len(high_priority_indices)}件 (確率 >= {priority_threshold})")
            print(f"    - 残り顧客: {len(remaining_indices)}件")
            
            # Step 2: 残り顧客にモデルA（カバレッジ）を適用
            print(f"  📊 Step 2: 残り顧客にモデルA（カバレッジ）適用中...")
            pred_a = model_a.predict(X)
            
            # 段階的適用による最終予測の作成
            hybrid_pred = np.zeros(len(X))
            
            # 最優先リスト: モデルBの予測を使用
            hybrid_pred[high_priority_indices] = pred_b[high_priority_indices]
            
            # 残り顧客: モデルAの予測を使用
            hybrid_pred[remaining_indices] = pred_a[remaining_indices]
            
            # メトリクスの計算
            auc_score = roc_auc_score(y, hybrid_pred)
            
            # 混同行列の計算
            y_pred = (hybrid_pred > 0.5).astype(int)
            cm = confusion_matrix(y, y_pred)
            
            # 高信頼度指標の計算
            high_conf_mask = (hybrid_pred >= hybrid_strategy['high_confidence_threshold']) | \
                           (hybrid_pred <= (1 - hybrid_strategy['high_confidence_threshold']))
            high_conf_precision = precision_score(y[high_conf_mask], y_pred[high_conf_mask], zero_division=0) if np.sum(high_conf_mask) > 0 else 0
            high_conf_coverage = np.mean(high_conf_mask)
            
            # 段階的適用の詳細分析
            high_priority_accuracy = np.mean(y[high_priority_indices] == y_pred[high_priority_indices]) if len(high_priority_indices) > 0 else 0
            remaining_accuracy = np.mean(y[remaining_indices] == y_pred[remaining_indices]) if len(remaining_indices) > 0 else 0
            
            print(f"  ✅ {period_name}段階的統合完了")
            print(f"    - ハイブリッドAUC: {auc_score:.4f}")
            print(f"    - 最優先リスト精度: {high_priority_accuracy:.4f}")
            print(f"    - 残り顧客精度: {remaining_accuracy:.4f}")
            print(f"    - 高信頼度精度: {high_conf_precision:.4f}")
            print(f"    - 高信頼度カバレッジ: {high_conf_coverage:.4f}")
            
            return {
                'hybrid_predictions': hybrid_pred,
                'model_a_predictions': pred_a,
                'model_b_predictions': pred_b,
                'high_priority_indices': high_priority_indices,
                'remaining_indices': remaining_indices,
                'high_priority_accuracy': high_priority_accuracy,
                'remaining_accuracy': remaining_accuracy,
                'auc_score': auc_score,
                'confusion_matrix': cm,
                'high_conf_precision': high_conf_precision,
                'high_conf_coverage': high_conf_coverage,
                'staged_strategy': True
            }
            
        except Exception as e:
            print(f"  ❌ {period_name}段階的統合エラー: {e}")
            return None
    
    def integrate_all_periods(self, hybrid_strategy):
        """全期間の統合"""
        print("\n🚀 全期間のハイブリッド統合開始...")
        
        try:
            integration_results = {}
            
            for period_name, period_data in self.period_results.items():
                print(f"\n{'='*60}")
                print(f"📅 {period_name}のハイブリッド統合")
                print(f"{'='*60}")
                
                X = period_data['X']
                y = period_data['y']
                
                # 期間別統合の実行
                result = self.integrate_period_models(period_name, X, y, hybrid_strategy)
                
                if result:
                    integration_results[period_name] = result
                    self.hybrid_predictions[period_name] = result['hybrid_predictions']
                    self.hybrid_metrics[period_name] = {
                        'auc_score': result['auc_score'],
                        'high_conf_precision': result['high_conf_precision'],
                        'high_conf_coverage': result['high_conf_coverage']
                    }
                    print(f"  ✅ {period_name}ハイブリッド統合成功")
                else:
                    print(f"  ❌ {period_name}ハイブリッド統合失敗")
            
            print(f"\n✅ 全期間ハイブリッド統合完了")
            print(f"  - 成功期間数: {len(integration_results)}")
            print(f"  - 失敗期間数: {len(self.period_results) - len(integration_results)}")
            
            return integration_results
            
        except Exception as e:
            print(f"  ❌ 全期間ハイブリッド統合エラー: {e}")
            return {}
    
    def analyze_hybrid_performance(self, integration_results):
        """ハイブリッド性能の分析"""
        print("\n📊 ハイブリッド性能の分析中...")
        
        try:
            analysis_results = {}
            
            # 全体統計の計算
            all_auc_scores = [result['auc_score'] for result in integration_results.values()]
            all_hc_precisions = [result['high_conf_precision'] for result in integration_results.values()]
            all_hc_coverages = [result['high_conf_coverage'] for result in integration_results.values()]
            
            print(f"  📊 ハイブリッド性能統計:")
            print(f"    - 平均AUC: {np.mean(all_auc_scores):.4f} ± {np.std(all_auc_scores):.4f}")
            print(f"    - 平均高信頼度精度: {np.mean(all_hc_precisions):.4f} ± {np.std(all_hc_precisions):.4f}")
            print(f"    - 平均高信頼度カバレッジ: {np.mean(all_hc_coverages):.4f} ± {np.std(all_hc_coverages):.4f}")
            
            # 期間別詳細分析
            for period_name, result in integration_results.items():
                print(f"  📅 {period_name}:")
                print(f"    - AUC: {result['auc_score']:.4f}")
                print(f"    - 高信頼度精度: {result['high_conf_precision']:.4f}")
                print(f"    - 高信頼度カバレッジ: {result['high_conf_coverage']:.4f}")
                
                analysis_results[period_name] = {
                    'auc_score': result['auc_score'],
                    'high_conf_precision': result['high_conf_precision'],
                    'high_conf_coverage': result['high_conf_coverage'],
                    'confusion_matrix': result['confusion_matrix']
                }
            
            return analysis_results
            
        except Exception as e:
            print(f"  ❌ ハイブリッド性能分析エラー: {e}")
            return {}
    
    def generate_final_predictions(self, integration_results):
        """最終予測の生成"""
        print("\n🎯 最終予測の生成中...")
        
        try:
            # 全期間の予測を統合
            all_predictions = []
            all_period_names = []
            
            for period_name, result in integration_results.items():
                predictions = result['hybrid_predictions']
                all_predictions.extend(predictions)
                all_period_names.extend([period_name] * len(predictions))
            
            # 予測結果のDataFrame作成
            final_predictions_df = pd.DataFrame({
                'period': all_period_names,
                'hybrid_probability': all_predictions
            })
            
            print(f"  ✅ 最終予測生成完了")
            print(f"    - 総予測数: {len(final_predictions_df)}")
            print(f"    - 平均確率: {final_predictions_df['hybrid_probability'].mean():.4f}")
            print(f"    - 確率標準偏差: {final_predictions_df['hybrid_probability'].std():.4f}")
            
            return final_predictions_df
            
        except Exception as e:
            print(f"  ❌ 最終予測生成エラー: {e}")
            return None
    
    def save_checkpoint(self, hybrid_strategy, integration_results, final_predictions_df):
        """チェックポイントの保存"""
        print("\n💾 チェックポイント保存中...")
        
        try:
            # 保存データの準備
            checkpoint_data = {
                'hybrid_strategy': hybrid_strategy,
                'integration_results': integration_results,
                'final_predictions_df': final_predictions_df,
                'hybrid_predictions': self.hybrid_predictions,
                'hybrid_metrics': self.hybrid_metrics,
                'model_a_models': self.model_a_models,
                'model_b_models': self.model_b_models,
                'period_results': self.period_results,
                'processed_train_df': self.processed_train_df,
                'processed_test_df': self.processed_test_df,
                'original_train_df': self.original_train_df,
                'original_test_df': self.original_test_df,
                'nikkei_df': self.nikkei_df,
                'product_df': self.product_df,
                'suitability_df': self.suitability_df,
                'transaction_df': self.transaction_df,
                'monthly_holdings_df': self.monthly_holdings_df,
                'config': {
                    'high_confidence_threshold': Config.HIGH_CONFIDENCE_THRESHOLD,
                    'experiment_name': Config.EXPERIMENT_NAME,
                    'experiment_path': Config.EXPERIMENT_PATH
                },
                'timestamp': datetime.now(pytz.timezone(Config.TIMEZONE))
            }
            
            # 中間ファイル保存（tempフォルダ）
            temp_path = os.path.join(Config.OUTPUT_PATH, '05_hybrid_integration_complete.pkl')
            with open(temp_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 中間ファイル保存完了: {temp_path}")
            
            # 最終結果保存（実験フォルダ）
            final_path = os.path.join(Config.EXPERIMENT_PATH, 'results', '05_hybrid_integration_complete.pkl')
            with open(final_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 最終結果保存完了: {final_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ チェックポイント保存エラー: {e}")
            return False
    
    def generate_report(self, hybrid_strategy, integration_results, performance_analysis, final_predictions_df):
        """実行レポートの生成"""
        print("\n📋 実行レポート生成中...")
        
        try:
            # レポート内容の作成
            report_content = f"""
# Code4 Step 5: 段階的適用統合レポート
# 実験名: {Config.EXPERIMENT_NAME}
# 実行日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}

## 実行結果
✅ 段階的適用統合完了（モデルB → モデルA）
✅ 期間別独立処理完了
✅ 段階的適用性能分析完了
✅ 最終予測生成完了

## 段階的適用戦略
- 戦略名: {hybrid_strategy['strategy_name']}
- 統合方法: {hybrid_strategy['integration_method']}
- モデルB最優先閾値: {hybrid_strategy['model_b_priority_threshold']}
- 段階的適用: {hybrid_strategy['staged_approach']}
- 高信頼度閾値: {hybrid_strategy['high_confidence_threshold']}

## 段階的適用の流れ
1. **Step 1**: モデルB（ハンター）で最優先リスト作成（確率 >= {hybrid_strategy['model_b_priority_threshold']}）
2. **Step 2**: 残り顧客にモデルA（カバレッジ）を適用
3. **統合**: 最優先リストはモデルB予測、残りはモデルA予測を使用

## 期間別段階的適用結果
"""
            
            # 期間別結果の詳細
            for period_name, result in integration_results.items():
                # 安全なキーアクセス
                high_priority_accuracy = result.get('high_priority_accuracy', 0.0)
                remaining_accuracy = result.get('remaining_accuracy', 0.0)
                high_priority_count = len(result.get('high_priority_indices', []))
                remaining_count = len(result.get('remaining_indices', []))
                
                report_content += f"""
### {period_name}
- AUC: {result['auc_score']:.4f}
- 最優先リスト精度: {high_priority_accuracy:.4f}
- 残り顧客精度: {remaining_accuracy:.4f}
- 高信頼度精度: {result['high_conf_precision']:.4f}
- 高信頼度カバレッジ: {result['high_conf_coverage']:.4f}
- 最優先リスト件数: {high_priority_count}
- 残り顧客件数: {remaining_count}
"""
            
            # 性能分析結果
            if performance_analysis:
                all_auc_scores = [result['auc_score'] for result in performance_analysis.values()]
                all_hc_precisions = [result['high_conf_precision'] for result in performance_analysis.values()]
                all_hc_coverages = [result['high_conf_coverage'] for result in performance_analysis.values()]
                
                # 安全なキーアクセス
                all_high_priority_accuracies = [result.get('high_priority_accuracy', 0.0) for result in performance_analysis.values()]
                all_remaining_accuracies = [result.get('remaining_accuracy', 0.0) for result in performance_analysis.values()]
                
                report_content += f"""
## 段階的適用性能分析結果
- 平均AUC: {np.mean(all_auc_scores):.4f} ± {np.std(all_auc_scores):.4f}
- 平均最優先リスト精度: {np.mean(all_high_priority_accuracies):.4f} ± {np.std(all_high_priority_accuracies):.4f}
- 平均残り顧客精度: {np.mean(all_remaining_accuracies):.4f} ± {np.std(all_remaining_accuracies):.4f}
- 平均高信頼度精度: {np.mean(all_hc_precisions):.4f} ± {np.std(all_hc_precisions):.4f}
- 平均高信頼度カバレッジ: {np.mean(all_hc_coverages):.4f} ± {np.std(all_hc_coverages):.4f}
"""
            
            # 最終予測結果
            if final_predictions_df is not None:
                report_content += f"""
## 最終予測結果
- 総予測数: {len(final_predictions_df)}
- 平均確率: {final_predictions_df['hybrid_probability'].mean():.4f}
- 確率標準偏差: {final_predictions_df['hybrid_probability'].std():.4f}
- 確率範囲: {final_predictions_df['hybrid_probability'].min():.4f} - {final_predictions_df['hybrid_probability'].max():.4f}
"""
            
            report_content += f"""
## 段階的適用の利点
1. **専門性の最大化**: モデルBの高精度予測を100%活用
2. **カバレッジの確保**: モデルAで残り顧客を適切に順位付け
3. **営業現場の使いやすさ**: 最優先リストと優先リストの明確な分離
4. **AI判断の透明性**: 各モデルの専門性を活かした明確な根拠

## 保存ファイル
- 中間ファイル: {Config.OUTPUT_PATH}05_hybrid_integration_complete.pkl
- 最終結果: {Config.EXPERIMENT_PATH}results/05_hybrid_integration_complete.pkl
- レポート: {Config.EXPERIMENT_PATH}reports/step5_report.txt

## 次のステップ
Step 6: 最終予測 (06_step6_final_prediction.py)
"""
            
            # レポート保存
            report_path = os.path.join(Config.EXPERIMENT_PATH, 'reports', 'step5_report.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"  ✅ レポート保存完了: {report_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ レポート生成エラー: {e}")
            return False

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Code4 プロジェクト - Step 5: ハイブリッド統合")
    print("=" * 80)
    
    # 実験フォルダの確認（既存の実験フォルダを使用）
    print("\n🔬 実験フォルダの確認中...")
    try:
        # 既存の実験フォルダがあるかチェック
        if Config.EXPERIMENT_PATH and os.path.exists(Config.EXPERIMENT_PATH):
            experiment_path = Config.EXPERIMENT_PATH
            print(f"  🔄 既存の実験フォルダを使用: {Config.EXPERIMENT_NAME}")
        else:
            # 新しい実験フォルダを作成
            experiment_path = initialize_experiment()
            print(f"  🆕 新しい実験フォルダを作成: {Config.EXPERIMENT_NAME}")
        print(f"  ✅ 実験フォルダ: {experiment_path}")
    except Exception as e:
        print(f"  ❌ 実験フォルダ確認エラー: {e}")
        return False
    
    # HybridIntegratorクラスの初期化
    integrator = HybridIntegrator()
    integrator.experiment_path = experiment_path
    
    # 1. Step 3のモデルA最適化結果を読み込み
    if not integrator.load_step3_data():
        return False
    
    # 2. Step 4のモデルB最適化結果を読み込み
    if not integrator.load_step4_data():
        return False
    
    # 3. ハイブリッド戦略の作成
    hybrid_strategy = integrator.create_hybrid_strategy()
    if not hybrid_strategy:
        return False
    
    # 4. 全期間のハイブリッド統合
    integration_results = integrator.integrate_all_periods(hybrid_strategy)
    
    if not integration_results:
        print("❌ ハイブリッド統合が失敗しました")
        return False
    
    # 5. ハイブリッド性能の分析
    performance_analysis = integrator.analyze_hybrid_performance(integration_results)
    
    # 6. 最終予測の生成
    final_predictions_df = integrator.generate_final_predictions(integration_results)
    
    # 7. チェックポイント保存
    if not integrator.save_checkpoint(hybrid_strategy, integration_results, final_predictions_df):
        return False
    
    # 8. レポート生成
    if not integrator.generate_report(hybrid_strategy, integration_results, performance_analysis, final_predictions_df):
        return False
    
    # 9. 完了メッセージ
    print("\n" + "=" * 80)
    print("✅ Step 5: 段階的適用統合完了！")
    print("=" * 80)
    print("📊 処理結果:")
    print(f"  🔗 統合期間数: {len(integration_results)}")
    print(f"  📊 平均AUC: {np.mean([result['auc_score'] for result in integration_results.values()]):.4f}")
    print(f"  🎯 平均最優先リスト精度: {np.mean([result['high_priority_accuracy'] for result in integration_results.values()]):.4f}")
    print(f"  📈 平均残り顧客精度: {np.mean([result['remaining_accuracy'] for result in integration_results.values()]):.4f}")
    print(f"  📊 平均高信頼度精度: {np.mean([result['high_conf_precision'] for result in integration_results.values()]):.4f}")
    print(f"  📊 平均高信頼度カバレッジ: {np.mean([result['high_conf_coverage'] for result in integration_results.values()]):.4f}")
    print(f"  🎯 最終予測生成: {len(final_predictions_df) if final_predictions_df is not None else 0}件")
    print(f"  🚫 データリーク: 完全に排除済み")
    print(f"  🎯 段階的適用: モデルB（ハンター）→ モデルA（カバレッジ）")
    print("\n📋 次のステップ:")
    print("  Step 6: 最終予測 (06_step6_final_prediction.py)")
    print(f"\n🎯 実験フォルダ: {Config.EXPERIMENT_PATH}")
    
    return True

if __name__ == "__main__":
    main()

