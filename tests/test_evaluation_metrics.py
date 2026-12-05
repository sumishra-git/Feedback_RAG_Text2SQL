import math

from src.evaluation.iteration_metrics import convergence_rate, query_reformulation_effectiveness
from src.evaluation.retrieval_metrics import gold_tables_from_sql, precision_at_k, recall_at_k
from src.evaluation.sql_metrics import QuestionOutcome, execution_accuracy, valid_efficiency_score


def test_recall_and_precision_at_k():
    relevant = {"patient", "visit", "doctor"}
    retrieved = {"patient", "visit", "department"}
    assert recall_at_k(relevant, retrieved) == 2 / 3
    assert precision_at_k(relevant, retrieved, k=3) == 2 / 3


def test_gold_tables_ignores_keywords_columns_and_ctes():
    tables = ["account", "order", "trans", "district"]
    sql = (
        "WITH t AS (SELECT account FROM trans) "
        "SELECT T1.account_id FROM account AS T1 INNER JOIN `order` AS T2 "
        "ON T1.account_id = T2.account_id WHERE T1.district_id IN (SELECT * FROM t) "
        "ORDER BY T2.amount DESC LIMIT 1"
    )
    assert gold_tables_from_sql(sql, tables) == {"account", "order", "trans"}


def test_gold_tables_maps_case_insensitively():
    assert gold_tables_from_sql("SELECT COUNT(*) FROM patient", ["Patient", "Laboratory"]) == {"Patient"}


def test_execution_accuracy_counts_exact_matches():
    outcomes = [
        QuestionOutcome([(1,)], [(1,)], 0.1, 0.1),
        QuestionOutcome([(1,)], [(2,)], 0.1, 0.1),
    ]
    assert execution_accuracy(outcomes) == 0.5


def test_valid_efficiency_score_rewards_speed_on_correct_answers():
    # predicted is correct and twice as fast as gold -> ratio = sqrt(0.1/0.05) = sqrt(2)
    outcomes = [QuestionOutcome([(1,)], [(1,)], 0.10, 0.05)]
    assert math.isclose(valid_efficiency_score(outcomes), math.sqrt(2), rel_tol=1e-6)


def test_convergence_rate():
    failed_first = {1, 2, 3}
    eventually_succeeded = {1, 2, 4}
    assert convergence_rate(failed_first, eventually_succeeded) == 2 / 3


def test_query_reformulation_effectiveness_positive_when_recall_improves():
    recalls = [0.4, 0.6, 0.8]
    assert math.isclose(query_reformulation_effectiveness(recalls), 0.2, rel_tol=1e-6)
