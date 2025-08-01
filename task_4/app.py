# Install PuLP (uncomment if needed)
# !pip install pulp

import pulp

# Initialize the model
model = pulp.LpProblem("Workforce_Scheduling", pulp.LpMinimize)

# Decision variables: number of employees per shift
x_m = pulp.LpVariable("Morning_Shift", lowBound=0, cat="Integer")    # Morning shift
x_a = pulp.LpVariable("Afternoon_Shift", lowBound=0, cat="Integer")  # Afternoon shift
x_n = pulp.LpVariable("Night_Shift", lowBound=0, cat="Integer")      # Night shift

# Objective function: Minimize total labor cost
model += 120 * x_m + 144 * x_a + 176 * x_n, "Total_Labor_Cost"

# Constraints
model += x_m >= 5, "Morning_Staffing"
model += x_a >= 8, "Afternoon_Staffing"
model += x_n >= 4, "Night_Staffing"
model += x_m + x_a + x_n <= 20, "Employee_Availability"

# Solve the model
model.solve()

# Print results
print("Status:", pulp.LpStatus[model.status])

print("\nOptimal Staffing Plan:")
print(f"Morning Shift (6 AM–2 PM): {x_m.varValue} employees")
print(f"Afternoon Shift (2 PM–10 PM): {x_a.varValue} employees")
print(f"Night Shift (10 PM–6 AM): {x_n.varValue} employees")
print(f"Total Daily Labor Cost: ${pulp.value(model.objective)}")

# Employee utilization
total_employees_used = x_m.varValue + x_a.varValue + x_n.varValue
print(f"\nTotal Employees Used: {total_employees_used}/20 ({total_employees_used/20*100:.1f}%)")
