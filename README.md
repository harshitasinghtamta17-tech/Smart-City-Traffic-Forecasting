# Smart City Traffic Patterns Forecasting

## Company
Universal Consulting & Technologies (UCT)

## Background of the Project
This project focuses on modernizing municipal traffic management through data science. By analyzing historical vehicle count data across four major city junctions, we aim to transition the local government from a reactive traffic management stance to a proactive, predictive model.

## Problem Statement Relevance
Urban traffic congestion leads to economic inefficiency and increased carbon emissions. A key challenge is that traffic flows are non-linear and change drastically during holidays, weekends, and festival seasons compared to regular workdays. Failing to anticipate these peaks results in city gridlock. Building a robust machine learning system allows city planners to optimize signal timings and infrastructure resources well ahead of peak traffic hours.

## Design
The data framework processes chronological traffic logs by breaking down raw timestamps into structural time components (Hour, Day of Week, Month, Year). We explicitly mapped a binary holiday flag and weekend indicators to isolate non-working days. We then generated rolling lookbacks and hourly lag features to capture immediate traffic momentum before feeding the data into a machine learning regressor.

## Implementation Details
* **Technology Stack**: Python, VS Code, Git, GitHub
* **Libraries Used**: Pandas, NumPy, Scikit-Learn, LightGBM
* **Validation Strategy**: We used a strict 80/20 chronological time-series split. Shuffling data causes look-ahead data leakage, making a sequential split essential for realistic evaluation.

## Result
* The tree-based gradient boosting model successfully handled the unique, independent traffic signatures of all four junctions.
* Integrating the custom holiday calendar isolated weekday anomalies, lowering the model's global Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE).
* The final pipeline outputs a stable 24-hour look-ahead forecast that municipal teams can use for traffic signal scheduling.

## Learnings
* **Data Splitting Integrity**: In time-series domains, standard shuffled cross-validation leaks future data into past predictions. Data must always be kept in strict chronological order.
* **Contextual Features**: Machine learning algorithms cannot guess why traffic plummets on a random Tuesday unless they are given explicit contextual markers like a holiday index. Feature engineering is key to resolving outlier patterns.