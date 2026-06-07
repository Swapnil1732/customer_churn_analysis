
-- Analyze churn rate by contract type
-- Purpose: Identify which contract plans have the highest customer churn

SELECT 
    Contract,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
        2
    ) AS churn_rate_pct
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;



-- Segment customers based on tenure
-- Purpose: Understand churn behavior across customer lifecycle stages

SELECT 
    CASE 
        WHEN tenure BETWEEN 0 AND 12 THEN '1. New (0-12m)'
        WHEN tenure BETWEEN 13 AND 24 THEN '2. Growing (13-24m)'
        WHEN tenure BETWEEN 25 AND 48 THEN '3. Mature (25-48m)'
        ELSE '4. Loyal (48m+)'
    END AS customer_segment,

    COUNT(*) AS total_customers,

    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,

    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
        2
    ) AS churn_rate_pct

FROM customers
GROUP BY customer_segment
ORDER BY customer_segment;



-- Calculate revenue loss caused by churned customers
-- Purpose: Measure financial impact of customer churn

SELECT 
    SUM(
        CASE WHEN Churn = 'Yes'
        THEN MonthlyCharges
        ELSE 0
        END
    ) AS monthly_revenue_lost,

    SUM(
        CASE WHEN Churn = 'Yes'
        THEN TotalCharges
        ELSE 0
        END
    ) AS total_revenue_lost,

    COUNT(
        CASE WHEN Churn = 'Yes'
        THEN 1
        END
    ) AS churned_customers

FROM customers;



-- Analyze churn by internet service and contract combination
-- Purpose: Identify the highest-risk customer groups

SELECT 
    InternetService,
    Contract,

    COUNT(*) AS total_customers,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*),
        2
    ) AS churn_rate_pct

FROM customers
GROUP BY InternetService, Contract
ORDER BY churn_rate_pct DESC;



-- Identify customers likely to churn soon
-- Purpose: Create a retention target list

SELECT 
    customerID,
    tenure,
    Contract,
    MonthlyCharges,
    InternetService,
    PaymentMethod

FROM customers

WHERE 
    Contract = 'Month-to-month'
    AND tenure < 12
    AND MonthlyCharges > 65
    AND Churn = 'No'

ORDER BY MonthlyCharges DESC

LIMIT 20;



-- Analyze churn rate by payment method
-- Purpose: Understand whether payment behavior influences churn

SELECT 
    PaymentMethod,

    COUNT(*) AS total_customers,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*),
        2
    ) AS churn_rate_pct

FROM customers

GROUP BY PaymentMethod

ORDER BY churn_rate_pct DESC;



-- Compare churn behavior of senior and non-senior customers
-- Purpose: Identify whether age group impacts customer retention

SELECT 
    CASE
        WHEN SeniorCitizen = 1 THEN 'Senior'
        ELSE 'Non-Senior'
    END AS customer_type,

    COUNT(*) AS total_customers,

    ROUND(
        AVG(MonthlyCharges),
        2
    ) AS avg_monthly_charges,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*),
        2
    ) AS churn_rate_pct

FROM customers

GROUP BY SeniorCitizen;