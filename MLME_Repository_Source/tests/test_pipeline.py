import pandas as pd
from sklearn.preprocessing import OneHotEncoder
def test_unknown_category_handling():
    enc=OneHotEncoder(handle_unknown="ignore")
    enc.fit(pd.DataFrame({"category":["a","b"]}))
    assert enc.transform(pd.DataFrame({"category":["new"]})).shape[0]==1
