import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# -------------------------- 1. 页面配置：匹配截图样式 --------------------------
st.set_page_config(
    page_title="医疗费用预测应用",
    page_icon="🏥",
    layout="wide",  # 宽布局，匹配截图左右分栏
    initial_sidebar_state="expanded"  # 侧边栏默认展开
)

# -------------------------- 2. 自定义CSS：复刻截图样式细节 --------------------------
def apply_custom_css():
    st.markdown("""
    <style>
    /* 侧边栏样式：匹配截图的导航选中态 */
    [data-testid="stSidebar"] .css-1d391kg {background-color: #f0f2f6;}
    [data-testid="stSidebar"] .css-1v3fvcr {padding-top: 2rem;}
    [data-testid="stSidebar"] .stRadio > div > div {padding: 0.25rem 0;}
    [data-testid="stSidebar"] .stRadio [aria-checked="true"] + div {
        background-color: #d9e8f5;
        border-radius: 4px;
    }
    [data-testid="stSidebar"] .stRadio label {font-size: 0.9rem;}
    
    /* 主页面样式：匹配截图的文字排版 */
    .css-1v0mbdj {padding: 2rem 3rem;}
    h1 {font-size: 1.8rem; font-weight: 600; margin-bottom: 1rem;}
    h2 {font-size: 1.4rem; font-weight: 600; margin: 1.5rem 0 0.5rem 0;}
    p, li {font-size: 0.95rem; line-height: 1.6;}
    .stNumberInput, .stRadio, .stSelectbox {margin-bottom: 1.2rem;}
    .stButton > button {padding: 0.4rem 1rem; font-size: 0.9rem;}
    .css-1dimb5e {margin-top: 1rem;}  /* 预测结果间距 */
    </style>
    """, unsafe_allow_html=True)

apply_custom_css()

# -------------------------- 3. 生成内置中文数据集 --------------------------
def create_insurance_data():
    data = pd.DataFrame({
        "年龄": np.random.randint(18, 70, size=1000),
        "性别": np.random.choice(["男性", "女性"], size=1000),
        "BMI": np.round(np.random.uniform(15, 40), 2),
        "子女数量": np.random.randint(0, 5, size=1000),
        "是否吸烟": np.random.choice(["是", "否"], size=1000, p=[0.2, 0.8]),
        "区域": np.random.choice(["东南部", "西北部", "西南部", "东北部"], size=1000),
    })
    data["医疗费用"] = (data["年龄"] * 200 + data["BMI"] * 300 + data["子女数量"] * 500 
                    + (data["是否吸烟"]=="是")*30000 + np.random.randint(1000,5000,size=1000))
    return data

# -------------------------- 4. 训练模型 --------------------------
def train_model():
    st.info("正在加载数据集并训练模型...")
    df = create_insurance_data()
    X = df[["年龄", "性别", "BMI", "子女数量", "是否吸烟", "区域"]]
    y = df["医疗费用"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numerical_features = ["年龄", "BMI", "子女数量"]
    categorical_features = ["性别", "是否吸烟", "区域"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_features)
        ]
    )
    model = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42))])
    model.fit(X_train, y_train)
    joblib.dump(model, "medical_cost_model.pkl")
    return model

# -------------------------- 5. 加载模型 --------------------------
try:
    model = joblib.load("medical_cost_model.pkl")
except FileNotFoundError:
    model = train_model()

# -------------------------- 6. 页面布局：完全复刻截图 --------------------------
# 侧边栏导航
with st.sidebar:
    st.markdown("### 导航")
    page = st.radio(
        "",
        ["简介", "预测医疗费用"],
        index=1 if st.session_state.get("page", "预测医疗费用") == "预测医疗费用" else 0,
        key="page_radio"
    )

# 主页面
if page == "简介":
    st.markdown("### 欢迎使用")
    st.markdown("## 医疗费用预测应用")
    st.write("这个应用利用机器学习模型来预测医疗费用，为保险公司的保险定价提供参考。")
    
    st.markdown("## 背景介绍")
    st.markdown("""
    - 开发目标: 帮助保险公司合理定价保险产品，控制风险
    - 模型算法: 利用随机森林回归算法训练医疗费用预测模型
    """)
    
    st.markdown("## 使用指南")
    st.markdown("""
    - 输入准确完整的被保险人信息，可以得到更准确的费用预测
    - 预测结果可以作为保险定价的重要参考，但需审慎决策
    - 有任何问题欢迎联系我们的技术支持
    """)
    st.write("技术支持: 🔗 support@example.com")

elif page == "预测医疗费用":
    st.write("这个应用利用机器学习模型来预测医疗费用，为保险公司的保险定价提供参考。")
    st.markdown("""
    - 输入信息: 在下面输入被保险人的个人信息、疾病信息等
    - 费用预测: 应用会预测被保险人的未来医疗费用支出
    """)
    
    # 输入框区域：完全匹配截图顺序和样式
    with st.container():
        # 年龄
        st.markdown("年龄")
        age = st.number_input("", min_value=0, max_value=120, value=18, key="age", label_visibility="collapsed")
        
        # 性别
        st.markdown("性别")
        gender = st.radio("", ["男性", "女性"], index=0, key="gender", label_visibility="collapsed")
        
        # BMI
        st.markdown("BMI")
        bmi = st.number_input("", min_value=0.0, max_value=50.0, value=20.00, key="bmi", label_visibility="collapsed")
        
        # 子女数量
        st.markdown("子女数量:")
        children = st.number_input("", min_value=0, max_value=10, value=0, key="children", label_visibility="collapsed")
        
        # 是否吸烟
        st.markdown("是否吸烟")
        smoker = st.radio("", ["是", "否"], index=0, key="smoker", label_visibility="collapsed")
        
        # 区域
        st.markdown("区域")
        region = st.selectbox("", ["东南部", "西北部", "西南部", "东北部"], index=0, key="region", label_visibility="collapsed")
        
        # 预测按钮
        if st.button("预测费用", key="predict_btn"):
            # 构造输入数据
            input_data = pd.DataFrame({
                "年龄": [age], "性别": [gender], "BMI": [bmi],
                "子女数量": [children], "是否吸烟": [smoker], "区域": [region]
            })
            # 预测
            predict_cost = model.predict(input_data)[0]
            st.write(f"根据您输入的数据，预测该客户的医疗费用是: **{predict_cost:.2f}**")
    
    # 技术支持
    st.markdown("技术支持: 🔗 support@example.com")
