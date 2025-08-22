#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 5: ハイブリッド戦略統合とGoogle Drive保存（期間5含む修正版）
段階的実行フレームワーク - Step 5（修正版）
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import japanize_matplotlib
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# 日本語表示設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

class Step5HybridIntegrationRevised:
    """Step 5: ハイブリッド戦略統合クラス（期間5含む修正版）"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.temp_path = "/content/drive/MyDrive/MDXQ/temp"
        self.enhanced_features = None
        self.selected_features = None
        self.model_a_results = {}
        self.model_b_results = {}
        self.hybrid_results = {}
        self.high_confidence_threshold = 0.8
        
        print("=================================================================================")
        print("🔄 Step 5: ハイブリッド戦略統合とGoogle Drive保存（期間5含む修正版）")
        print("=================================================================================")
        print(f"🏠 ベースパス: {self.base_path}")
        print(f"📁 一時保存パス: {self.temp_path}")
        print("🎯 目標: 全期間（1-6）でのハイブリッド戦略統合")
        print("📊 期間5の特性を考慮した戦略設計")
    
    def check_previous_steps(self):
        """前のステップの確認"""
        
        step3_file = os.path.join(self.temp_path, "03_model_a_results.pkl")
        step4_file = os.path.join(self.temp_path, "04_model_b_results.pkl")
        
        if not os.path.exists(step3_file):
            print(f"    ❌ Step 3データが見つかりません: {step3_file}")
            print("    🔄 Step 3を先に実行してください")
            return False
        
        if not os.path.exists(step4_file):
            print(f"    ❌ Step 4データが見つかりません: {step4_file}")
            print("    🔄 Step 4を先に実行してください")
            return False
        
        print(f"    ✅ Step 3データを発見: {step3_file}")
        print(f"    ✅ Step 4データを発見: {step4_file}")
        return True
    
    def load_previous_results(self):
        """前のステップの結果読み込み"""
        
        print("\n📂 前のステップの結果読み込み中...")
        
        try:
            # Step 3データ読み込み
            step3_file = os.path.join(self.temp_path, "03_model_a_results.pkl")
            with open(step3_file, 'rb') as f:
                step3_data = pickle.load(f)
            
            self.model_a_results = step3_data['optimization_results']
            self.enhanced_features = step3_data['enhanced_features']
            self.selected_features = step3_data['selected_features']
            
            print(f"    ✅ Step 3データ読み込み完了")
            print(f"    📊 モデルA結果: {len(self.model_a_results)}期間")
            
            # Step 4データ読み込み
            step4_file = os.path.join(self.temp_path, "04_model_b_results.pkl")
            with open(step4_file, 'rb') as f:
                step4_data = pickle.load(f)
            
            self.model_b_results = step4_data['optimization_results']
            self.high_confidence_threshold = step4_data['high_confidence_threshold']
            
            print(f"    ✅ Step 4データ読み込み完了")
            print(f"    📊 モデルB結果: {len(self.model_b_results)}期間")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def check_existing_hybrid_revised(self):
        """既存ハイブリッド結果の確認（修正版）"""
        
        step5_file = os.path.join(self.temp_path, "05_hybrid_results_revised.pkl")
        
        if os.path.exists(step5_file):
            print(f"    📂 既存のStep 5修正版データを発見: {step5_file}")
            return True
        else:
            print(f"    ⚠️ 既存のStep 5修正版データが見つかりません")
            return False
    
    def analyze_period_5_characteristics(self):
        """期間5の特性分析"""
        
        print("\n🔍 期間5の特性分析...")
        
        # 期間5のデータ準備
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_5', 0) == 1
        ].copy()
        
        if train_data.empty:
            print("    ❌ 期間5のデータが見つかりません")
            return None
        
        X = train_data[self.selected_features].fillna(0)
        y = train_data['y']
        
        print(f"    📊 期間5データ: {X.shape}")
        print(f"    📊 ターゲット比率: {y.mean():.3f}")
        
        # 期間5の特性分析
        period5_characteristics = {
            'data_size': X.shape[0],
            'target_ratio': y.mean(),
            'feature_stats': {},
            'model_performance': {}
        }
        
        # 特徴量統計
        print(f"    📊 期間5特徴量統計:")
        for col in self.selected_features[:5]:  # 最初の5個
            if col in X.columns:
                mean_val = X[col].mean()
                std_val = X[col].std()
                period5_characteristics['feature_stats'][col] = {
                    'mean': mean_val,
                    'std': std_val
                }
                print(f"      {col}: 平均={mean_val:.3f}, 標準偏差={std_val:.3f}")
        
        # モデルAとBの期間5結果比較
        if 'period_5' in self.model_a_results and 'period_5' in self.model_b_results:
            model_a_metrics = self.model_a_results['period_5']['metrics']
            model_b_metrics = self.model_b_results['period_5']['metrics']
            
            period5_characteristics['model_performance'] = {
                'model_a': model_a_metrics,
                'model_b': model_b_metrics
            }
            
            print(f"    📊 期間5モデル比較:")
            print(f"      モデルA: AUC={model_a_metrics['auc']:.3f}, 高確信度={model_a_metrics['high_confidence_rate']:.1%}")
            print(f"      モデルB: AUC={model_b_metrics['auc']:.3f}, 高確信度={model_b_metrics['high_confidence_rate']:.1%}")
            
            # 期間5の特性判定
            if model_b_metrics['high_confidence_rate'] > 0.2:
                print(f"    🔍 期間5特性: 高確信度発見率が異常に高い（{model_b_metrics['high_confidence_rate']:.1%}）")
                print(f"    🔍 期間5特性: 高確信度精度が極めて低い（{model_b_metrics['high_confidence_precision']:.3f}）")
                print(f"    🔍 期間5特性: モデルBが過度に積極的な予測を行っている可能性")
        
        return period5_characteristics
    
    def create_hybrid_strategy_with_period5(self):
        """期間5を含めたハイブリッド戦略の作成"""
        
        print("\n🔄 期間5を含めたハイブリッド戦略作成中...")
        
        hybrid_strategy = {}
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            
            if period_key in self.model_a_results and period_key in self.model_b_results:
                model_a_metrics = self.model_a_results[period_key]['metrics']
                model_b_metrics = self.model_b_results[period_key]['metrics']
                
                # 期間5の特別処理
                if period == 5:
                    strategy = self._determine_period5_strategy(model_a_metrics, model_b_metrics)
                else:
                    strategy = self._determine_strategy(model_a_metrics, model_b_metrics)
                
                # ハイブリッド戦略の設計
                strategy_info = {
                    'period': period,
                    'model_a_auc': model_a_metrics['auc'],
                    'model_b_auc': model_b_metrics['auc'],
                    'model_a_high_conf_rate': model_a_metrics['high_confidence_rate'],
                    'model_b_high_conf_rate': model_b_metrics['high_confidence_rate'],
                    'model_b_high_conf_precision': model_b_metrics['high_confidence_precision'],
                    'strategy': strategy['strategy'],
                    'recommendation': strategy['recommendation'],
                    'period_specific_notes': strategy.get('notes', '')
                }
                
                hybrid_strategy[period_key] = strategy_info
                
                print(f"    📊 期間{period}: {strategy_info['strategy']} - {strategy_info['recommendation']}")
                if strategy_info['period_specific_notes']:
                    print(f"      📝 特記事項: {strategy_info['period_specific_notes']}")
        
        self.hybrid_results = hybrid_strategy
        return hybrid_strategy
    
    def _determine_period5_strategy(self, model_a_metrics, model_b_metrics):
        """期間5専用の戦略決定"""
        
        a_auc = model_a_metrics['auc']
        b_auc = model_b_metrics['auc']
        b_high_conf_rate = model_b_metrics['high_confidence_rate']
        b_high_conf_precision = model_b_metrics['high_confidence_precision']
        
        # 期間5の特性を考慮した戦略決定
        if b_high_conf_rate > 0.2 and b_high_conf_precision < 0.1:
            return {
                'strategy': "期間5専用戦略（モデルA優先）",
                'recommendation': "高確信度精度が極めて低いため、モデルAの安定性を重視",
                'notes': "高確信度発見率24.7%だが精度3.4%のため、モデルAの使用を推奨"
            }
        elif a_auc >= 0.6:
            return {
                'strategy': "期間5専用戦略（モデルA重視）",
                'recommendation': "モデルAの性能が良好なため、モデルAを中心とした戦略",
                'notes': "モデルAの安定性を活用した戦略"
            }
        else:
            return {
                'strategy': "期間5専用戦略（基本戦略）",
                'recommendation': "両モデルとも性能が低いため、基本戦略を採用",
                'notes': "期間5のデータ特性により性能が低下、基本アプローチを推奨"
            }
    
    def _determine_strategy(self, model_a_metrics, model_b_metrics):
        """通常期間の戦略決定"""
        
        a_auc = model_a_metrics['auc']
        b_auc = model_b_metrics['auc']
        b_high_conf_rate = model_b_metrics['high_confidence_rate']
        b_high_conf_precision = model_b_metrics['high_confidence_precision']
        
        # 戦略決定ロジック
        if b_high_conf_rate >= 0.01 and b_high_conf_precision >= 0.5:
            return {
                'strategy': "ハイブリッド戦略（高確信度優先）",
                'recommendation': "高確信度の精度が良好なため、高確信度を優先"
            }
        elif a_auc >= 0.65 and b_auc >= 0.6:
            return {
                'strategy': "ハイブリッド戦略（バランス型）",
                'recommendation': "両モデルの性能が良好なため、バランス型戦略"
            }
        elif a_auc >= 0.65:
            return {
                'strategy': "モデルA優先（カバレッジ重視）",
                'recommendation': "モデルAの性能が良好なため、カバレッジを重視"
            }
        elif b_high_conf_rate >= 0.005:
            return {
                'strategy': "モデルB優先（高確信度重視）",
                'recommendation': "高確信度発見率が良好なため、高確信度を重視"
            }
        else:
            return {
                'strategy': "基本戦略（モデルA使用）",
                'recommendation': "両モデルの性能が低いため、基本戦略を採用"
            }
    
    def _generate_recommendation(self, model_a_metrics, model_b_metrics):
        """推奨事項の生成"""
        
        a_auc = model_a_metrics['auc']
        b_auc = model_b_metrics['auc']
        b_high_conf_rate = model_b_metrics['high_confidence_rate']
        b_high_conf_precision = model_b_metrics['high_confidence_precision']
        
        recommendations = []
        
        if a_auc < 0.6:
            recommendations.append("モデルAの性能改善が必要")
        
        if b_high_conf_rate < 0.01:
            recommendations.append("高確信度発見率の向上が必要")
        
        if b_high_conf_precision < 0.5:
            recommendations.append("高確信度精度の向上が必要")
        
        if a_auc >= 0.65 and b_high_conf_rate >= 0.01:
            recommendations.append("良好な性能 - ハイブリッド戦略推奨")
        
        return "; ".join(recommendations) if recommendations else "現状維持"
    
    def create_sales_list_strategy_with_period5(self):
        """期間5を含めた営業リスト戦略の作成"""
        
        print("\n📋 期間5を含めた営業リスト戦略作成中...")
        
        sales_strategy = {}
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            
            if period_key in self.hybrid_results:
                strategy = self.hybrid_results[period_key]
                
                # 期間5の特別処理
                if period == 5:
                    sales_approach = {
                        'priority_1': '上位顧客（モデルA）',
                        'priority_2': '基本顧客',
                        'approach': '期間5専用アプローチ',
                        'expected_success_rate': '低-中',
                        'notes': '高確信度精度が低いため、モデルAの安定性を重視'
                    }
                else:
                    # 通常期間の営業リスト戦略
                    if strategy['strategy'] == "ハイブリッド戦略（高確信度優先）":
                        sales_approach = {
                            'priority_1': '高確信度顧客（モデルB）',
                            'priority_2': '中確信度顧客（モデルA）',
                            'approach': '段階的アプローチ',
                            'expected_success_rate': '高'
                        }
                    elif strategy['strategy'] == "ハイブリッド戦略（バランス型）":
                        sales_approach = {
                            'priority_1': '高確信度顧客（モデルB）',
                            'priority_2': '上位顧客（モデルA）',
                            'approach': '並行アプローチ',
                            'expected_success_rate': '中-高'
                        }
                    elif strategy['strategy'] == "モデルA優先（カバレッジ重視）":
                        sales_approach = {
                            'priority_1': '上位顧客（モデルA）',
                            'priority_2': '中位顧客（モデルA）',
                            'approach': '広範囲アプローチ',
                            'expected_success_rate': '中'
                        }
                    else:
                        sales_approach = {
                            'priority_1': '上位顧客（モデルA）',
                            'priority_2': '基本顧客',
                            'approach': '基本アプローチ',
                            'expected_success_rate': '低-中'
                        }
                
                sales_strategy[period_key] = sales_approach
                
                print(f"    📊 期間{period}: {sales_approach['approach']} - 期待成功率: {sales_approach['expected_success_rate']}")
                if 'notes' in sales_approach:
                    print(f"      📝 特記事項: {sales_approach['notes']}")
        
        return sales_strategy
    
    def generate_performance_summary_with_period5(self):
        """期間5を含めた性能サマリーの生成"""
        
        print("\n📊 期間5を含めたハイブリッド戦略性能サマリー:")
        print("=" * 60)
        
        # 全体統計
        model_a_aucs = []
        model_b_aucs = []
        model_b_high_conf_rates = []
        model_b_high_conf_precisions = []
        
        for period in range(1, 7):
            period_key = f'period_{period}'
            
            if period_key in self.model_a_results and period_key in self.model_b_results:
                model_a_metrics = self.model_a_results[period_key]['metrics']
                model_b_metrics = self.model_b_results[period_key]['metrics']
                
                model_a_aucs.append(model_a_metrics['auc'])
                model_b_aucs.append(model_b_metrics['auc'])
                model_b_high_conf_rates.append(model_b_metrics['high_confidence_rate'])
                model_b_high_conf_precisions.append(model_b_metrics['high_confidence_precision'])
        
        # 統計計算
        print(f"📊 モデルA統計:")
        print(f"  AUC平均: {np.mean(model_a_aucs):.3f} ± {np.std(model_a_aucs):.3f}")
        print(f"  AUC範囲: {min(model_a_aucs):.3f} - {max(model_a_aucs):.3f}")
        
        print(f"\n📊 モデルB統計:")
        print(f"  AUC平均: {np.mean(model_b_aucs):.3f} ± {np.std(model_b_aucs):.3f}")
        print(f"  AUC範囲: {min(model_b_aucs):.3f} - {max(model_b_aucs):.3f}")
        print(f"  高確信度率平均: {np.mean(model_b_high_conf_rates):.1%} ± {np.std(model_b_high_conf_rates):.1%}")
        print(f"  高確信度精度平均: {np.mean(model_b_high_conf_precisions):.3f} ± {np.std(model_b_high_conf_precisions):.3f}")
        
        # 戦略分布
        strategy_counts = {}
        for period_key, strategy in self.hybrid_results.items():
            strategy_name = strategy['strategy']
            strategy_counts[strategy_name] = strategy_counts.get(strategy_name, 0) + 1
        
        print(f"\n📊 戦略分布:")
        for strategy, count in strategy_counts.items():
            print(f"  {strategy}: {count}期間")
        
        # 目標達成判定
        print(f"\n🎯 目標達成判定:")
        avg_a_auc = np.mean(model_a_aucs)
        avg_b_high_conf_rate = np.mean(model_b_high_conf_rates)
        avg_b_high_conf_precision = np.mean(model_b_high_conf_precisions)
        
        print(f"  AUC 0.7目標: {avg_a_auc:.3f} ", end="")
        if avg_a_auc >= 0.7:
            print("✅ 達成！")
        elif avg_a_auc >= 0.65:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度1%目標: {avg_b_high_conf_rate:.1%} ", end="")
        if avg_b_high_conf_rate >= 0.01:
            print("✅ 達成！")
        elif avg_b_high_conf_rate >= 0.005:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        print(f"  高確信度精度0.5目標: {avg_b_high_conf_precision:.3f} ", end="")
        if avg_b_high_conf_precision >= 0.5:
            print("✅ 達成！")
        elif avg_b_high_conf_precision >= 0.3:
            print("🔸 ほぼ達成")
        else:
            print("⚠️ 要改善")
        
        # 期間5の特別分析
        print(f"\n📊 期間5特別分析:")
        period5_metrics = self.model_b_results['period_5']['metrics']
        print(f"  期間5高確信度率: {period5_metrics['high_confidence_rate']:.1%}")
        print(f"  期間5高確信度精度: {period5_metrics['high_confidence_precision']:.3f}")
        print(f"  期間5戦略: {self.hybrid_results['period_5']['strategy']}")
    
    def save_step5_revised_data(self):
        """Step 5修正版データの保存"""
        
        print("\n💾 Step 5修正版データ保存中...")
        
        try:
            # 営業リスト戦略作成
            sales_strategy = self.create_sales_list_strategy_with_period5()
            
            step5_data = {
                'hybrid_results': self.hybrid_results,
                'sales_strategy': sales_strategy,
                'model_a_results': self.model_a_results,
                'model_b_results': self.model_b_results,
                'enhanced_features': self.enhanced_features,
                'selected_features': self.selected_features,
                'high_confidence_threshold': self.high_confidence_threshold,
                'step': 5,
                'version': 'revised_with_period5',
                'description': '期間5を含めたハイブリッド戦略統合完了'
            }
            
            step5_file = os.path.join(self.temp_path, "05_hybrid_results_revised.pkl")
            
            with open(step5_file, 'wb') as f:
                pickle.dump(step5_data, f)
            
            print(f"    ✅ Step 5修正版データ保存完了: {step5_file}")
            print(f"    📊 保存内容:")
            print(f"      - ハイブリッド戦略: {len(self.hybrid_results)}期間（期間5含む）")
            print(f"      - 営業リスト戦略: {len(sales_strategy)}期間（期間5含む）")
            print(f"      - バージョン: revised_with_period5")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def load_step5_revised_data(self):
        """Step 5修正版データの読み込み"""
        
        print("\n📂 Step 5修正版データ読み込み中...")
        
        try:
            step5_file = os.path.join(self.temp_path, "05_hybrid_results_revised.pkl")
            
            if not os.path.exists(step5_file):
                print(f"    ❌ Step 5修正版データファイルが見つかりません: {step5_file}")
                return False
            
            with open(step5_file, 'rb') as f:
                step5_data = pickle.load(f)
            
            self.hybrid_results = step5_data['hybrid_results']
            self.model_a_results = step5_data['model_a_results']
            self.model_b_results = step5_data['model_b_results']
            self.enhanced_features = step5_data['enhanced_features']
            self.selected_features = step5_data['selected_features']
            self.high_confidence_threshold = step5_data['high_confidence_threshold']
            
            print(f"    ✅ Step 5修正版データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - ハイブリッド戦略: {len(self.hybrid_results)}期間（期間5含む）")
            print(f"      - バージョン: {step5_data.get('version', 'unknown')}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def execute_step5_revised(self):
        """Step 5修正版実行"""
        
        print("\n🚀 Step 5修正版実行開始...")
        
        # 前のステップ確認
        if not self.check_previous_steps():
            return False
        
        # 既存ハイブリッド結果確認
        if self.check_existing_hybrid_revised():
            print("    🔄 既存ハイブリッド結果修正版を使用してStep 5をスキップ")
            return self.load_step5_revised_data()
        
        # 前のステップ結果読み込み
        if not self.load_previous_results():
            return False
        
        # 期間5の特性分析
        period5_characteristics = self.analyze_period_5_characteristics()
        
        # 期間5を含めたハイブリッド戦略作成
        if not self.create_hybrid_strategy_with_period5():
            return False
        
        # 性能サマリー生成
        self.generate_performance_summary_with_period5()
        
        # データ保存
        if not self.save_step5_revised_data():
            return False
        
        print("\n✅ Step 5修正版完了！")
        return True

def main():
    """メイン実行関数"""
    
    # Step 5修正版実行クラス初期化
    step5_integration_revised = Step5HybridIntegrationRevised()
    
    # Step 5修正版実行
    if step5_integration_revised.execute_step5_revised():
        print("\n=================================================================================")
        print("🎯 Step 5修正版完了 - 期間5を含めたハイブリッド戦略統合完了")
        print("=================================================================================")
        print("✅ 完了項目:")
        print("  🔄 期間5を含めたハイブリッド戦略統合")
        print("  📋 期間5専用営業リスト戦略作成")
        print("  📊 期間5特性を考慮した性能サマリー生成")
        print("  💾 Step 5修正版データのGoogle Drive保存")
        print("\n🎯 次のステップ:")
        print("  📈 Step 6: 最終予測と営業リスト生成（期間5含む）")
    else:
        print("\n❌ Step 5修正版実行失敗")

if __name__ == "__main__":
    main()
