from src.ml.dataset_prep import load_dataset, CATEGORIES

def test_seed_dataset_covers_all_categories():
    texts,labels=load_dataset()
    assert set(labels) ==set(CATEGORIES)
    assert len(texts) ==len(labels)
    assert len(texts)>0