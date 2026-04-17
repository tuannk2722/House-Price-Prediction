# House Price Prediction

The "House Price Prediction" project focuses on predicting housing prices using machine learning techniques. By leveraging popular Python libraries such as NumPy, Pandas, Scikit-learn (sklearn), Matplotlib, Seaborn, and XGBoost, this project provides an end-to-end solution for accurate price estimation.

## Project Overview

The "House Price Prediction" project aims to develop a model that can accurately predict housing prices based on various features. This prediction task is of great significance in real estate and finance, enabling informed decision-making for buyers, sellers, and investors. By employing machine learning algorithms and a curated dataset, this project provides a powerful tool for estimating house prices.

## Key Features

- **Data Collection and Processing:** The project utilizes the "California Housing" dataset, which can be directly downloaded from the Scikit-learn library. The dataset contains features such as house age, number of rooms, population, and median income. Using Pandas, the data is processed and transformed to ensure it is suitable for analysis.

- **Data Visualization:** The project employs data visualization techniques to gain insights into the dataset. Matplotlib and Seaborn are utilized to create visualizations such as histograms, scatter plots, and correlation matrices. These visualizations provide a deeper understanding of the relationships between features and help identify trends and patterns.

- **Train-Test Split:** To evaluate the performance of the regression model, the project employs the train-test split technique. The dataset is split into training and testing subsets, ensuring that the model is trained on a portion of the data and evaluated on unseen data. This allows for an accurate assessment of the model's predictive capabilities.

- **Regression Model using XGBoost:** The project utilizes the XGBoost algorithm, a popular gradient boosting framework, to build the regression model. XGBoost is known for its ability to handle complex relationships between features and achieve high predictive accuracy. The Scikit-learn library provides an implementation of XGBoost that is utilized in this project.

- **Model Evaluation:** The project assesses the performance of the regression model using evaluation metrics such as R-squared error and mean absolute error. R-squared error measures the proportion of the variance in the target variable that can be explained by the model, while mean absolute error quantifies the average difference between the predicted and actual house prices. These metrics provide insights into the model's accuracy and precision. Additionally, a scatter plot is created to visualize the predicted prices against the actual prices.

## Getting Started

Để chạy dự án này trên máy tính của bạn (chạy local), hãy làm theo các bước sau:

### 1. Clone dự án về máy
```bash
git clone https://github.com/MYoussef885/House_Price_Prediction.git
cd House_Price_Prediction
```

### 2. Thiết lập Môi trường ảo (Khuyến nghị)
Bạn nên tạo một môi trường ảo để cài đặt các thư viện không ảnh hưởng đến hệ thống máy tính của bạn.
**Trên Windows:**
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```
**Trên Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Cài đặt các thư viện cần thiết
Dự án yêu cầu một số thư viện cơ bản của Python cũng như FastAPI để chạy server:
```bash
pip install fastapi uvicorn joblib scikit-learn pandas numpy
```

### 4. Khởi chạy Backend Server (API)
Khởi động máy chủ FastAPI bằng lệnh sau:
```bash
uvicorn app:app --reload
```
*Máy chủ API sẽ bắt đầu chạy tại địa chỉ: `http://localhost:8000`*

### 5. Mở Giao diện Web (Frontend)
- Bạn chỉ cần mở file `index.html` bằng bất kỳ trình duyệt web nào (như Chrome, Edge) bằng cách click đúp vào file đó.
- Điền các thông số về căn nhà và nhấn nút **"Dự đoán giá nhà"** để xem kết quả do mô hình AI dự đoán!

### 6. (Tùy chọn) Xem quá trình huấn luyện mô hình (Notebook)
Nếu bạn muốn xem quá trình phân tích dữ liệu và huấn luyện mô hình, bạn có thể chạy file `15_4_house_price_prediction.ipynb` trên Jupyter Notebook hoặc [Google Colab](https://colab.research.google.com/).

## Conclusion

The "House Price Prediction" project provides a practical solution for estimating housing prices based on various features. By leveraging data collection, preprocessing, visualization, XGBoost regression modeling, and model evaluation, this project offers a comprehensive approach to addressing the price prediction task. The project utilizes the "California Housing" dataset from Scikit-learn, ensuring a reliable and widely accessible data source.

## License

This project is licensed under the MIT license. See the [LICENSE](LICENSE) file for more information.

## Acknowledgements

This project is made possible by the contributions of the open-source community and the powerful libraries it provides, including NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, and XGBoost. I extend my gratitude to the developers and maintainers of these libraries for their valuable work. In addition, the mentor Siddhardan, visit his channel here : https://www.youtube.com/@Siddhardhan
