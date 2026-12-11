import json
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from app.research import ROOT, performance, ranking, review, shap_importance


class DashboardTests(unittest.TestCase):
    def test_saved_results(self):
        data = performance()
        self.assertEqual([round(v, 5) for v in data['Average Precision']], [0.08546, 0.10748])
        self.assertEqual([round(v, 5) for v in data['ROC-AUC']], [0.68338, 0.70007])
        self.assertEqual(list(data['Recall at 0.50']), [0, 0])
        self.assertAlmostEqual(ranking()['test_top_decile_event_capture'] * 100, 28.89, places=2)
        self.assertEqual(review()['selected_test_n'], 2856)
        self.assertEqual(review()['test_result']['tp'], 516)

    def test_shap_matches_saved_output(self):
        notebook = json.loads((ROOT / 'notebooks/logistic_regression_feature_importance.ipynb').read_text(encoding='utf-8'))
        outputs = '\n'.join(''.join(o.get('data', {}).get('text/plain', [])) for c in notebook['cells'] for o in c.get('outputs', []))
        for value in shap_importance()['Mean absolute SHAP']:
            self.assertIn(f'{value:.6f}', outputs)

    def test_navigation_and_charts_without_models(self):
        with patch('pickle.load', side_effect=AssertionError('No pickle loading allowed')):
            app = AppTest.from_file(str(ROOT / 'app/streamlit_app.py')).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric), 2)
            app.button[0].click().run()
            self.assertEqual(app.sidebar.radio[0].value, 'Model Performance')
            self.assertEqual(len(app.metric), 6)
            for metric in ['Average Precision', 'ROC-AUC', 'Recall at 0.50']:
                app.selectbox[0].set_value(metric).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get('plotly_chart')), 1)
            app.sidebar.radio[0].set_value('Model Explainability').run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get('plotly_chart')), 1)
            self.assertEqual([m.value for m in app.metric], ['28.89%', '2.89×', '87,978', '2,856', '516', '14.7%'])
            self.assertEqual(len(app.text_input), 0)
            self.assertEqual(len(app.number_input), 0)
            app.sidebar.radio[0].set_value('Home').run()
            self.assertFalse(app.exception)


if __name__ == '__main__':
    unittest.main()
