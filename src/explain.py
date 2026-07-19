import shap

def get_explainer(model):
    return shap.TreeExplainer(model)

def get_shap_values(explainer, X):
    return explainer.shap_values(X)

def plot_global_summary(explainer, X):
    shap_values = get_shap_values(explainer, X)
    shap.summary_plot(shap_values[1], X)

def plot_local_explanation(explainer, X_row):
    shap_values = explainer.shap_values(X_row)
    return shap.force_plot(
        explainer.expected_value[1],
        shap_values[1][0, :],
        X_row.iloc[0, :]
    )