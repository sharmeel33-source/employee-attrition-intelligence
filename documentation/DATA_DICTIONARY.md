# Data dictionary (fictional data)

Target: `Attrition` (Yes = left, No = stayed). 237 Yes, 1,233 No.

| Column | Meaning | Values |
|---|---|---|
| Age | Age in years (sensitive) | 18-60 |
| BusinessTravel | Travel frequency | Non-Travel, Travel_Rarely, Travel_Frequently |
| DailyRate, HourlyRate, MonthlyRate | Pay-rate fields; their definition is undocumented | numbers |
| Department | Department | Human Resources, Research & Development, Sales |
| DistanceFromHome | Distance to work, unit undocumented | 1-29 |
| Education | 1 Below college, 2 College, 3 Bachelor, 4 Master, 5 Doctor | 1-5 |
| EducationField | Field of study | 6 categories |
| EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction | 1 Low to 4 Very high | 1-4 |
| JobInvolvement | 1 Low to 4 Very high | 1-4 |
| WorkLifeBalance | 1 Bad, 2 Good, 3 Better, 4 Best | 1-4 |
| Gender | As recorded (sensitive) | Female, Male |
| JobLevel | Seniority level | 1-5 |
| JobRole | Role | 9 categories |
| MaritalStatus | (sensitive) | Single, Married, Divorced |
| MonthlyIncome | Monthly pay, currency undocumented | 1,009-19,999 |
| NumCompaniesWorked | Previous employers | 0-9 |
| OverTime | Works overtime | Yes, No |
| PercentSalaryHike | Last raise, percent | 11-25 |
| PerformanceRating | 3 Excellent, 4 Outstanding (only these occur) | 3-4 |
| StockOptionLevel | Stock option tier | 0-3 |
| TotalWorkingYears | Career length | 0-40 |
| TrainingTimesLastYear | Training sessions | 0-6 |
| YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager | Tenure measures | years |
| EmployeeNumber | Identifier, **not used** | unique |
| EmployeeCount, Over18, StandardHours | Constants, **not used** | 1, Y, 80 |

Engineered inside the pipeline: `TenureShareOfCareer`, `PromotionWaitShare`,
`ManagerTenureShare` (each is years / (reference years + 1)).

Value meanings for coded scales follow the commonly published dictionary for this dataset
and are not verified against an original IBM document.
