import numpy as np

from training.evaluation import roc_auc, segmentation_metrics


def test_required_metrics_are_reported_over_valid_fov():
    truth = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    scores = np.array([[0.9, 0.4, 0.8, 0.1]])
    valid = np.array([[1, 1, 1, 1]], dtype=np.uint8)
    result = segmentation_metrics(scores, truth, valid, 0.5)
    assert result['specificity'] == 0.5
    assert result['accuracy'] == 0.5
    assert result['roc_auc'] == 0.75
    assert result['mcc'] == 0.0

    excluded = np.array([[1, 1, 1, 0]], dtype=np.uint8)
    masked = segmentation_metrics(scores, truth, excluded, 0.5)
    assert masked['specificity'] == 0.0
    assert masked['accuracy'] == 1 / 3
    assert masked['roc_auc'] == 0.5


def test_auc_and_mcc_are_undefined_when_their_denominator_is_zero():
    valid = np.ones((2, 2), dtype=np.uint8)
    all_negative = segmentation_metrics(np.array([[0.1, 0.2], [0.3, 0.4]]),
                                        np.zeros((2, 2)), valid, 0.5)
    assert all_negative['roc_auc'] is None
    assert all_negative['mcc'] is None
    assert all_negative['specificity'] == 1.0
    assert all_negative['accuracy'] == 1.0

    all_positive = segmentation_metrics(np.array([[0.9, 0.8], [0.7, 0.6]]),
                                        np.ones((2, 2)), valid, 0.5)
    assert all_positive['roc_auc'] is None
    assert all_positive['mcc'] is None
    assert all_positive['specificity'] is None


def test_roc_auc_averages_tied_scores():
    truth = np.array([[1, 0, 1, 0]])
    scores = np.array([[0.8, 0.8, 0.2, 0.2]])
    result = segmentation_metrics(scores, truth, np.ones_like(truth), 0.5)
    assert np.isclose(result['roc_auc'], 0.5)
    assert roc_auc([0, 0, 1, 1], [0.0, 0.4, 0.4, 0.9]) == 0.875
    assert roc_auc([0, 1], [1.0, 0.0]) == 0.0
    assert roc_auc([], []) is None


def test_cldice_distinguishes_disjoint_and_empty_skeletons():
    truth = np.zeros((7, 7), dtype=np.uint8)
    truth[1, 1:6] = 1
    disjoint = np.flipud(truth)
    valid = np.ones_like(truth)
    assert segmentation_metrics(disjoint, truth, valid, 0.5)['cldice'] == 0.0
    assert segmentation_metrics(truth, truth, valid, 0.5)['cldice'] == 1.0
    assert segmentation_metrics(np.zeros_like(truth), truth, valid, 0.5)['cldice'] is None
    assert segmentation_metrics(truth, truth, np.zeros_like(valid), 0.5)['cldice'] is None
