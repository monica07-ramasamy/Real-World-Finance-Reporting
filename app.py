import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import datetime
from datetime import datetime, timedelta, date
from passlib.hash import sha256_crypt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
import calendar
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Expense Tracker",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        border: none;
        padding: 0.5rem 1rem;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .ai-insight {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
    }
    .category-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .budget-warning {
        background-color: #ff4444;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.8; }
        100% { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    defaults = {
        'logged_in': False,
        'username': None,
        'user_id': None,
        'role': None,
        'page': 'login',
        'reset_email': None,
        'reset_token': None,
        'edit_transaction': None,
        'return_page': 'dashboard',
        'budgets': {},
        'goals': [],
        'theme': 'light',
        'notifications': [],
        'ml_models': {},
        'predictions': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# Database setup
def init_db():
    conn = None
    try:
        conn = sqlite3.connect('expense_ai.db')
        c = conn.cursor()
        
        # Users table
        c.execute('''CREATE TABLE IF NOT EXISTS users
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      first_name TEXT NOT NULL,
                      last_name TEXT NOT NULL,
                      email TEXT UNIQUE NOT NULL,
                      username TEXT UNIQUE NOT NULL,
                      password TEXT NOT NULL,
                      role TEXT DEFAULT 'user',
                      monthly_income REAL DEFAULT 0,
                      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        
        # Transactions table
        c.execute('''CREATE TABLE IF NOT EXISTS transactions
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      user_id INTEGER NOT NULL,
                      amount REAL NOT NULL,
                      description TEXT NOT NULL,
                      category TEXT NOT NULL,
                      type TEXT DEFAULT 'expense',
                      date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                      tags TEXT,
                      location TEXT,
                      FOREIGN KEY (user_id) REFERENCES users (id))''')
        
        # Budgets table
        c.execute('''CREATE TABLE IF NOT EXISTS budgets
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      user_id INTEGER NOT NULL,
                      category TEXT NOT NULL,
                      amount REAL NOT NULL,
                      month INTEGER NOT NULL,
                      year INTEGER NOT NULL,
                      FOREIGN KEY (user_id) REFERENCES users (id))''')
        
        # Savings goals table
        c.execute('''CREATE TABLE IF NOT EXISTS goals
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      user_id INTEGER NOT NULL,
                      name TEXT NOT NULL,
                      target_amount REAL NOT NULL,
                      current_amount REAL DEFAULT 0,
                      deadline DATE,
                      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                      FOREIGN KEY (user_id) REFERENCES users (id))''')
        
        # Recurring expenses table
        c.execute('''CREATE TABLE IF NOT EXISTS recurring
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      user_id INTEGER NOT NULL,
                      description TEXT NOT NULL,
                      amount REAL NOT NULL,
                      category TEXT NOT NULL,
                      frequency TEXT NOT NULL,
                      next_date DATE NOT NULL,
                      FOREIGN KEY (user_id) REFERENCES users (id))''')
        
        conn.commit()
    except Exception as e:
        st.error(f"Database initialization error: {e}")
    finally:
        if conn:
            conn.close()

init_db()

# Database connection helper
def get_db_connection():
    conn = sqlite3.connect('expense_ai.db')
    conn.row_factory = sqlite3.Row
    return conn

# AI/ML Functions
class ExpenseAIAnalyzer:
    def __init__(self, user_id):
        self.user_id = user_id
        self.load_data()
    
    def load_data(self):
        """Load transaction data for ML analysis"""
        conn = None
        try:
            conn = get_db_connection()
            c = conn.cursor()
            c.execute("""SELECT * FROM transactions 
                         WHERE user_id = ? 
                         ORDER BY date""", (self.user_id,))
            self.transactions = c.fetchall()
            
            if self.transactions:
                self.df = pd.DataFrame([dict(t) for t in self.transactions])
                self.df['date'] = pd.to_datetime(self.df['date'])
                self.df['month'] = self.df['date'].dt.month
                self.df['year'] = self.df['date'].dt.year
                self.df['day'] = self.df['date'].dt.day
                self.df['dayofweek'] = self.df['date'].dt.dayofweek
                self.df['is_weekend'] = self.df['dayofweek'].isin([5, 6]).astype(int)
            else:
                self.df = pd.DataFrame()
        except Exception as e:
            st.error(f"Error loading data: {e}")
            self.transactions = []
            self.df = pd.DataFrame()
        finally:
            if conn:
                conn.close()
    
    def predict_next_month_expenses(self):
        """Predict next month's expenses using Linear Regression"""
        if len(self.transactions) < 3:
            return None, "Need at least 3 months of data"
        
        try:
            # Aggregate monthly expenses
            monthly = self.df.groupby(['year', 'month'])['amount'].sum().reset_index()
            monthly['time_idx'] = range(len(monthly))
            
            X = monthly['time_idx'].values.reshape(-1, 1)
            y = monthly['amount'].values
            
            model = LinearRegression()
            model.fit(X, y)
            
            next_month_idx = len(monthly)
            prediction = model.predict([[next_month_idx]])[0]
            
            # Calculate confidence
            confidence = model.score(X, y) * 100
            
            return {
                'predicted_amount': max(0, prediction),
                'confidence': max(0, min(100, confidence)),
                'trend': 'increasing' if model.coef_[0] > 0 else 'decreasing'
            }, None
        except Exception as e:
            return None, f"Prediction error: {str(e)}"
    
    def detect_anomalies(self):
        """Detect anomalous transactions using Isolation Forest"""
        if len(self.transactions) < 10:
            return []
        
        try:
            # Prepare features
            features = self.df[['amount', 'day', 'dayofweek', 'is_weekend']].copy()
            
            # One-hot encode categories
            category_encoded = pd.get_dummies(self.df['category'], prefix='cat')
            features = pd.concat([features, category_encoded], axis=1)
            
            model = IsolationForest(contamination=0.1, random_state=42)
            predictions = model.fit_predict(features)
            
            anomalies = self.df[predictions == -1].to_dict('records')
            return anomalies
        except Exception as e:
            return []
    
    def predict_category(self, description, amount):
        """Predict category based on description and amount"""
        # Simple rule-based categorization
        keywords = {
            'Food & Dining': ['restaurant', 'cafe', 'food', 'lunch', 'dinner', 'groceries', 'pizza', 'burger', 'coffee', 'starbucks', 'mcdonald', 'kfc', 'panda', 'sushi', 'pasta'],
            'Shopping': ['amazon', 'walmart', 'target', 'clothes', 'shoes', 'bag', 'electronics', 'best buy', 'costco', 'mall', 'apparel', 'accessories'],
            'Transportation': ['uber', 'lyft', 'taxi', 'bus', 'train', 'gas', 'fuel', 'parking', 'subway', 'metro', 'car', 'auto'],
            'Bills & Utilities': ['electricity', 'water', 'internet', 'phone', 'bill', 'utility', 'gas bill', 'wifi', 'spectrum', 'comcast', 'rent', 'mortgage'],
            'Entertainment': ['movie', 'netflix', 'spotify', 'concert', 'game', 'theater', 'hulu', 'disney', 'hbo', 'cinema', 'streaming'],
            'Healthcare': ['doctor', 'hospital', 'medicine', 'pharmacy', 'dentist', 'clinic', 'health', 'cvs', 'walgreens', 'medical'],
            'Education': ['course', 'book', 'university', 'college', 'tuition', 'school', 'class', 'training', 'textbook'],
            'Salary': ['salary', 'paycheck', 'wage', 'income', 'payroll', 'bonus'],
            'Investment': ['stock', 'investment', 'dividend', 'etf', 'mutual fund', 'roth', 'ira', '401k'],
            'Bank':['Credit Card','SBI','Debit card','ATM']
        }
        
        description_lower = description.lower()
        for cat, words in keywords.items():
            if any(word in description_lower for word in words):
                return cat
        
        return "Other"
    
    def get_spending_patterns(self):
        """Analyze spending patterns and trends"""
        patterns = {}
        
        if len(self.transactions) >= 5 and not self.df.empty:
            try:
                # Day of week analysis
                dow_spending = self.df.groupby('dayofweek')['amount'].mean()
                if not dow_spending.empty:
                    patterns['highest_spending_day'] = int(dow_spending.idxmax())
                    patterns['lowest_spending_day'] = int(dow_spending.idxmin())
                
                # Weekend vs Weekday
                weekend_data = self.df[self.df['is_weekend'] == 1]
                weekday_data = self.df[self.df['is_weekend'] == 0]
                
                weekend_avg = weekend_data['amount'].mean() if not weekend_data.empty else 0
                weekday_avg = weekday_data['amount'].mean() if not weekday_data.empty else 0
                patterns['weekend_ratio'] = weekend_avg / weekday_avg if weekday_avg > 0 else 1
                
                # Category frequency
                if not self.df.empty:
                    category_freq = self.df['category'].value_counts()
                    patterns['most_frequent_category'] = str(category_freq.index[0]) if len(category_freq) > 0 else None
                
                # Average transaction by category
                patterns['category_avg'] = self.df.groupby('category')['amount'].mean().to_dict()
            except Exception as e:
                pass
        
        return patterns
    
    def get_smart_recommendations(self):
        """Generate powered recommendations"""
        recommendations = []
        
        if len(self.transactions) < 10:
            return recommendations
        
        try:
            patterns = self.get_spending_patterns()
            
            # Budget recommendations
            current_month = datetime.now().month
            current_year = datetime.now().year
            current_month_data = self.df[
                (self.df['date'].dt.month == current_month) & 
                (self.df['date'].dt.year == current_year)
            ]
            
            if not current_month_data.empty:
                category_totals = current_month_data.groupby('category')['amount'].sum()
                
                for category, spent in category_totals.items():
                    category_data = self.df[self.df['category'] == category]
                    if not category_data.empty:
                        avg_spent = category_data['amount'].mean() * 20
                        if spent > avg_spent * 0.8:
                            recommendations.append({
                                'type': 'budget_alert',
                                'category': category,
                                'message': f"⚠️ You've spent ₹{spent:.2f} on {category}. Consider setting a monthly budget of ₹{avg_spent:.2f}",
                                'priority': 'high' if spent > avg_spent else 'medium'
                            })
            
            # Savings recommendations
            if patterns.get('weekend_ratio', 1) > 1.5:
                recommendations.append({
                    'type': 'saving_tip',
                    'message': "💰 You spend much more on weekends. Try planning free activities!",
                    'priority': 'medium'
                })
            
            # Subscription detection
            recurring = self.detect_recurring_payments()
            if recurring:
                total_subscriptions = sum(r['amount'] for r in recurring)
                recommendations.append({
                    'type': 'subscription',
                    'message': f"📱 You have {len(recurring)} recurring payments totaling ₹{total_subscriptions:.2f}/month. Review unused subscriptions!",
                    'priority': 'medium'
                })
        except Exception as e:
            pass
        
        return recommendations
    
    def detect_recurring_payments(self):
        """Detect potential recurring payments"""
        if len(self.transactions) < 10:
            return []
        
        try:
            recurring = []
            self.df['description_lower'] = self.df['description'].str.lower()
            
            for (desc, amount), group in self.df.groupby(['description_lower', 'amount']):
                if len(group) >= 2:
                    dates = group['date'].sort_values()
                    if len(dates) >= 2:
                        intervals = (dates.diff().dt.days.dropna())
                        if not intervals.empty and intervals.std() < 5:
                            recurring.append({
                                'description': desc.title(),
                                'amount': float(amount),
                                'frequency': f"Every {intervals.mean():.0f} days",
                                'category': str(group['category'].iloc[0])
                            })
            
            return recurring[:5]
        except Exception as e:
            return []

# Authentication functions
def login_user(username, password):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        
        if user and sha256_crypt.verify(password, user['password']):
            st.session_state.logged_in = True
            st.session_state.username = user['username']
            st.session_state.user_id = user['id']
            st.session_state.role = user['role']
            st.session_state.page = 'dashboard'
            return True, "Login successful"
        return False, "Invalid username or password"
    except Exception as e:
        return False, f"Login error: {str(e)}"
    finally:
        if conn:
            conn.close()

def register_user(first_name, last_name, email, username, password, monthly_income=0):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        
        c.execute("SELECT * FROM users WHERE email = ?", (email,))
        if c.fetchone():
            return False, "Email already registered"
        
        c.execute("SELECT * FROM users WHERE username = ?", (username,))
        if c.fetchone():
            return False, "Username already taken"
        
        hashed_password = sha256_crypt.encrypt(password)
        c.execute("""INSERT INTO users (first_name, last_name, email, username, password, monthly_income) 
                     VALUES (?, ?, ?, ?, ?, ?)""",
                  (first_name, last_name, email, username, hashed_password, monthly_income))
        conn.commit()
        return True, "Registration successful!"
    except Exception as e:
        return False, f"Registration failed: {str(e)}"
    finally:
        if conn:
            conn.close()

# Transaction functions
def add_transaction(user_id, amount, description, category, type='expense', tags='', location=''):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("""INSERT INTO transactions 
                     (user_id, amount, description, category, type, tags, location) 
                     VALUES (?, ?, ?, ?, ?, ?, ?)""",
                  (user_id, amount, description, category, type, tags, location))
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error adding transaction: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_monthly_income(user_id):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT monthly_income FROM users WHERE id = ?", (user_id,))
        result = c.fetchone()
        return float(result['monthly_income']) if result and result['monthly_income'] else 0
    except Exception as e:
        return 0
    finally:
        if conn:
            conn.close()

def update_income(user_id, income):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE users SET monthly_income = ? WHERE id = ?", (income, user_id))
        conn.commit()
        return True
    except Exception as e:
        return False
    finally:
        if conn:
            conn.close()

def set_budget(user_id, category, amount, month, year):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("""DELETE FROM budgets 
                     WHERE user_id = ? AND category = ? AND month = ? AND year = ?""",
                  (user_id, category, month, year))
        if amount > 0:
            c.execute("""INSERT INTO budgets (user_id, category, amount, month, year) 
                         VALUES (?, ?, ?, ?, ?)""",
                      (user_id, category, amount, month, year))
        conn.commit()
        return True
    except Exception as e:
        return False
    finally:
        if conn:
            conn.close()

def get_budgets(user_id, month, year):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("""SELECT * FROM budgets 
                     WHERE user_id = ? AND month = ? AND year = ?""",
                  (user_id, month, year))
        return c.fetchall()
    except Exception as e:
        return []
    finally:
        if conn:
            conn.close()

def get_budget_status(user_id, month, year):
    """Get budget vs actual spending"""
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        
        # Get budgets
        c.execute("""SELECT * FROM budgets 
                     WHERE user_id = ? AND month = ? AND year = ?""",
                  (user_id, month, year))
        budgets = c.fetchall()
        
        # Get actual spending
        c.execute("""SELECT category, COALESCE(SUM(amount), 0) as spent 
                     FROM transactions 
                     WHERE user_id = ? 
                     AND type = 'expense'
                     AND strftime('%m', date) = ? 
                     AND strftime('%Y', date) = ? 
                     GROUP BY category""",
                  (user_id, str(month).zfill(2), str(year)))
        actual = {row['category']: float(row['spent']) for row in c.fetchall()}
        
        status = []
        for budget in budgets:
            budget_dict = dict(budget)
            spent = actual.get(budget_dict['category'], 0)
            remaining = float(budget_dict['amount']) - spent
            percentage = (spent / float(budget_dict['amount']) * 100) if float(budget_dict['amount']) > 0 else 0
            
            status.append({
                'category': budget_dict['category'],
                'budget': float(budget_dict['amount']),
                'spent': spent,
                'remaining': remaining,
                'percentage': round(percentage, 1),
                'status': 'good' if remaining >= 0 else 'exceeded'
            })
        
        return status
    except Exception as e:
        return []
    finally:
        if conn:
            conn.close()

def get_monthly_transactions(user_id):
    """Get transactions for current month"""
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("""SELECT * FROM transactions 
                     WHERE user_id = ? 
                     AND strftime('%m', date) = strftime('%m', 'now') 
                     AND strftime('%Y', date) = strftime('%Y', 'now')
                     AND type = 'expense'
                     ORDER BY date DESC""", (user_id,))
        return c.fetchall()
    except Exception as e:
        return []
    finally:
        if conn:
            conn.close()

def get_filtered_transactions(user_id, month, year):
    """Get transactions filtered by month and year"""
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        
        if month == "00":
            c.execute("""SELECT * FROM transactions 
                         WHERE strftime('%Y', date) = ? 
                         AND user_id = ? 
                         ORDER BY date DESC""", (str(year), user_id))
        else:
            c.execute("""SELECT * FROM transactions 
                         WHERE strftime('%m', date) = ? 
                         AND strftime('%Y', date) = ? 
                         AND user_id = ? 
                         ORDER BY date DESC""", (str(month).zfill(2), str(year), user_id))
        
        return c.fetchall()
    except Exception as e:
        return []
    finally:
        if conn:
            conn.close()

def delete_transaction(transaction_id):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("DELETE FROM transactions WHERE id = ?", (transaction_id,))
        conn.commit()
        return True
    except Exception as e:
        return False
    finally:
        if conn:
            conn.close()

def update_transaction(transaction_id, amount, description):
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("""UPDATE transactions 
                     SET amount = ?, description = ? 
                     WHERE id = ?""", (amount, description, transaction_id))
        conn.commit()
        return True
    except Exception as e:
        return False
    finally:
        if conn:
            conn.close()

# UI Components
def ai_insight_card(title, message, icon="🤖"):
    """Display insight in a beautiful card"""
    st.markdown(f"""
    <div class="ai-insight">
        <h3>{icon} {title}</h3>
        <p style="font-size: 1.1rem; margin-top: 0.5rem;">{message}</p>
    </div>
    """, unsafe_allow_html=True)

# Page Functions
def show_login_page():
    st.title("🔐 Welcome Back!")
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.form("login_form"):
            st.markdown("### Login to Your Account")
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            
            submitted = st.form_submit_button("Login", use_container_width=True)
            
            if submitted:
                if username and password:
                    success, message = login_user(username, password)
                    if success:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)
                else:
                    st.warning("Please fill in all fields")
        
        st.markdown("---")
        st.markdown("### New to Expense Manager?")
        if st.button("Create New Account", use_container_width=True):
            st.session_state.page = 'signup'
            st.rerun()

def show_signup_page():
    st.title("📝 Create Your Account")
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.form("signup_form"):
            st.markdown("### Personal Information")
            
            col_left, col_right = st.columns(2)
            with col_left:
                first_name = st.text_input("First Name", placeholder="John")
            with col_right:
                last_name = st.text_input("Last Name", placeholder="Doe")
            
            email = st.text_input("Email Address", placeholder="john@example.com")
            username = st.text_input("Username", placeholder="johndoe")
            
            st.markdown("### Security")
            password = st.text_input("Password", type="password", 
                                   placeholder="At least 4 characters")
            confirm_password = st.text_input("Confirm Password", type="password")
            
            st.markdown("### Financial Profile")
            monthly_income = st.number_input("Monthly Income (₹)", 
                                           min_value=0.0, 
                                           step=100.0,
                                           help="This helps us provide better insights")
            st.markdown("### Bank Details (Optional)")
            st.caption("If you want to track your online transactions automatically, enter your bank details. Otherwise, you can leave this section empty.")
        
            bank_name = st.text_input("Bank Name (Optional)")
            account_number = st.text_input("Account Number (Optional)")
            account_type = st.selectbox(
            "Account Type (Optional)",
            ["", "Savings", "Current", "Salary", "Other"]
        )
            ifsc_code = st.text_input("IFSC Code (Optional)")
            
            submitted = st.form_submit_button("Register", use_container_width=True)
            
            if submitted:
                if not all([first_name, last_name, email, username, password, confirm_password]):
                    st.warning("Please fill in all fields")
                elif password != confirm_password:
                    st.error("Passwords do not match")
                elif len(password) < 4:
                    st.error("Password must be at least 4 characters long")
                else:
                    success, message = register_user(
                        first_name, last_name, email, username, password, monthly_income
                    )
                    if success:
                        st.success(message)
                        st.balloons()
                        st.session_state.page = 'login'
                        st.rerun()
                    else:
                        st.error(message)
        
        st.markdown("---")
        st.markdown("Already have an account?")
        if st.button("Login Here", use_container_width=True):
            st.session_state.page = 'login'
            st.rerun()

def show_dashboard():
    st.title("📊 Dashboard")
    
    user_id = st.session_state.user_id
    
    # Get statistics
    monthly_transactions = get_monthly_transactions(user_id)
    monthly_total = sum(float(t['amount']) for t in monthly_transactions) if monthly_transactions else 0
    monthly_income = get_monthly_income(user_id)
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Monthly Expenses", f"₹{monthly_total:,.2f}")
    with col2:
        st.metric("Monthly Income", f"₹{monthly_income:,.2f}")
    with col3:
        savings = monthly_income - monthly_total
        st.metric("Monthly Savings", f"₹{savings:,.2f}")
    with col4:
        savings_rate = (savings / monthly_income * 100) if monthly_income > 0 else 0
        st.metric("Savings Rate", f"{savings_rate:.1f}%")
    
    st.divider()
    
    # Recent transactions
    st.subheader("📋 Recent Transactions")
    
    if monthly_transactions:
        for trans in monthly_transactions[:5]:
            trans_dict = dict(trans)
            with st.container():
                cols = st.columns([3, 2, 2, 1])
                cols[0].write(f"**{trans_dict['description']}**")
                cols[1].write(f"₹{float(trans_dict['amount']):,.2f}")
                cols[2].write(trans_dict['category'])
                cols[3].write(trans_dict['date'][:10])
                st.divider()
    else:
        st.info("No transactions found for this month.")
    
    # Quick add button
    if st.button("➕ Add New Transaction", use_container_width=True):
        st.session_state.page = 'add_transaction'
        st.rerun()

def show_add_transaction_page():
    st.title("➕ Add New Transaction")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.form("add_transaction_form", clear_on_submit=True):
            st.markdown("### Transaction Details")
            
            col_left, col_right = st.columns(2)
            with col_left:
                amount = st.number_input("Amount (₹)", 
                                       min_value=0.01, 
                                       step=0.01, 
                                       format="%.2f",
                                       placeholder="0.00")
                transaction_type = st.selectbox("Type", ["expense", "income"])
            
            with col_right:
                categories = ["Bank","Food & Dining", "Shopping", "Transportation", 
                            "Bills & Utilities", "Entertainment", "Healthcare", 
                            "Education", "Salary", "Investment", "Other"]
                category = st.selectbox("Category", categories)
                date = st.date_input("Date", value=datetime.now())
            
            description = st.text_input("Description", 
                                      placeholder="e.g., Grocery shopping at Walmart")
            
            st.markdown("### Additional Information (Optional)")
            col_left, col_right = st.columns(2)
            with col_left:
                tags = st.text_input("Tags", placeholder="food, essentials, weekly")
            with col_right:
                location = st.text_input("Location", placeholder="City, Store")
            
            submitted = st.form_submit_button("Add Transaction", use_container_width=True)
            
            if submitted:
                if amount > 0 and description:
                    # Use to predict category if not manually selected
                    if category == "Other" and transaction_type == "expense":
                        analyzer = ExpenseAIAnalyzer(st.session_state.user_id)
                        predicted_category = analyzer.predict_category(description, amount)
                        category = predicted_category
                    
                    if add_transaction(st.session_state.user_id, amount, description, 
                                     category, transaction_type, tags, location):
                        st.success("✅ Transaction added successfully!")
                        st.balloons()
                        st.rerun()
                else:
                    st.warning("Please fill in amount and description")
    
    with col2:
        st.markdown("### 💡 Quick Tips")
        st.info("""
        **Smart Features:**
        #- predicts categories automatically
        - Add tags for better organization
        - Track both expenses and income
        - Recurring transactions will be detected automatically
        """)
        
        # Show recent transactions
        st.markdown("### 📋 Recent Activity")
        transactions = get_monthly_transactions(st.session_state.user_id)
        if transactions:
            for trans in transactions[:3]:
                trans_dict = dict(trans)
                st.markdown(f"""
                **₹{float(trans_dict['amount']):,.2f}** - {trans_dict['description']}  
                {trans_dict['category']} • {trans_dict['date'][:10]}
                """)
        else:
            st.write("No transactions yet")

def show_ai_dashboard():
    st.title("🤖 Powered Insights")
    st.markdown("---")
    
    user_id = st.session_state.user_id
    
    # Initialize Analyzer
    analyzer = ExpenseAIAnalyzer(user_id)
    
    if len(analyzer.transactions) < 5:
        st.warning("Add more transactions to unlock insights! Need at least 5 transactions.")
        return
    
    # Top metrics row
    monthly_income = get_monthly_income(user_id)
    monthly_expenses = sum(float(t['amount']) for t in get_monthly_transactions(user_id)) if get_monthly_transactions(user_id) else 0
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Monthly Income", f"₹{monthly_income:,.2f}")
    with col2:
        st.metric("Monthly Expenses", f"₹{monthly_expenses:,.2f}")
    with col3:
        savings = monthly_income - monthly_expenses
        st.metric("Monthly Savings", f"₹{savings:,.2f}")
    with col4:
        savings_rate = (savings / monthly_income * 100) if monthly_income > 0 else 0
        st.metric("Savings Rate", f"{savings_rate:.1f}%")
    
    st.divider()
    
    # Insights Section
    col1, col2 = st.columns([3, 2])
    
    with col1:
        # Next month prediction
        st.subheader("📈 Spending Forecast")
        prediction, error = analyzer.predict_next_month_expenses()
        if prediction:
            ai_insight_card(
                "Next Month Prediction",
                f"I predict your expenses next month will be **₹{prediction['predicted_amount']:,.2f}** "
                f"with {prediction['confidence']:.1f}% confidence. "
                f"Trend is **{prediction['trend']}** compared to historical data."
            )
            
            # Create forecast chart
            fig = go.Figure()
            
            # Historical data
            df = analyzer.df
            monthly = df.groupby(df['date'].dt.to_period('M'))['amount'].sum()
            
            fig.add_trace(go.Scatter(
                x=monthly.index.astype(str),
                y=monthly.values,
                mode='lines+markers',
                name='Historical',
                line=dict(color='blue', width=2)
            ))
            
            # Add prediction
            next_month = (datetime.now() + timedelta(days=30)).strftime('%Y-%m')
            fig.add_trace(go.Scatter(
                x=[next_month],
                y=[prediction['predicted_amount']],
                mode='markers',
                name='Predicted',
                marker=dict(color='red', size=15, symbol='star')
            ))
            
            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Amount (₹)",
                showlegend=True,
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            ai_insight_card(
                "Not Enough Data",
                "Add more transactions (at least 3 months) to enable predictions!",
                icon="📊"
            )
        
        # Smart recommendations
        st.subheader("💡 Smart Recommendations")
        recommendations = analyzer.get_smart_recommendations()
        if recommendations:
            for rec in recommendations[:3]:
                if rec['priority'] == 'high':
                    st.error(rec['message'])
                else:
                    st.info(rec['message'])
        else:
            st.info("No specific recommendations at this time. Keep tracking your expenses!")
    
    with col2:
        # Anomaly detection
        st.subheader("⚠️ Anomaly Detection")
        anomalies = analyzer.detect_anomalies()
        if anomalies:
            st.error(f"Found {len(anomalies)} unusual transactions!")
            for anomaly in anomalies[:3]:
                st.write(f"• ₹{float(anomaly['amount']):.2f} - {anomaly['description']}")
        else:
            st.success("No unusual spending patterns detected!")
        
        st.divider()
        
        # Spending patterns
        st.subheader("📊 Spending Patterns")
        patterns = analyzer.get_spending_patterns()
        if patterns:
            days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            if 'highest_spending_day' in patterns:
                day_idx = patterns['highest_spending_day']
                if 0 <= day_idx < len(days):
                    st.metric("Highest Spending Day", days[day_idx])
            if 'weekend_ratio' in patterns:
                ratio = patterns['weekend_ratio']
                st.metric("Weekend vs Weekday", f"{ratio:.1f}x")
            if 'most_frequent_category' in patterns and patterns['most_frequent_category']:
                st.metric("Most Frequent Category", patterns['most_frequent_category'])
        
        st.divider()
        
        # Recurring payments
        st.subheader("🔄 Recurring Payments")
        recurring = analyzer.detect_recurring_payments()
        if recurring:
            for rec in recurring[:3]:
                st.write(f"• {rec['description']}: ₹{rec['amount']:.2f} ({rec['frequency']})")
            total_monthly = sum(r['amount'] for r in recurring)
            st.warning(f"Total monthly recurring: ₹{total_monthly:,.2f}")
        else:
            st.info("No recurring payments detected")

def show_budget_planner():
    st.title("🎯 Budget Planner & Goals")
    st.markdown("---")
    
    user_id = st.session_state.user_id
    current_month = datetime.now().month
    current_year = datetime.now().year
    
    tab1, tab2, tab3 = st.tabs(["💰 Budget Setup", "🎯 Savings Goals", "📊 Budget Analysis"])
    
    with tab1:
        st.subheader("Set Monthly Budgets")
        
        # Get current income
        monthly_income = get_monthly_income(user_id)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            new_income = st.number_input("Monthly Income", 
                                        value=float(monthly_income),
                                        min_value=0.0,
                                        step=100.0,
                                        format="%.2f")
            if new_income != monthly_income:
                if update_income(user_id, new_income):
                    st.success("Income updated successfully!")
                    st.rerun()
        
        st.divider()
        
        # Budget categories
        categories = ["Food & Dining", "Shopping", "Transportation", 
                     "Bills & Utilities", "Entertainment", "Healthcare", 
                     "Education","Bank" "Other"]
        
        col1, col2, col3 = st.columns(3)
        
        current_budgets = get_budgets(user_id, current_month, current_year)
        budget_dict = {b['category']: float(b['amount']) for b in current_budgets} if current_budgets else {}
        
        for i, category in enumerate(categories):
            with [col1, col2, col3][i % 3]:
                default_budget = budget_dict.get(category, 0.0)
                budget = st.number_input(
                    f"{category}",
                    value=float(default_budget),
                    min_value=0.0,
                    step=50.0,
                    format="%.2f",
                    key=f"budget_{category}"
                )
                if st.button(f"Set {category} Budget", key=f"btn_{category}"):
                    if set_budget(user_id, category, budget, current_month, current_year):
                        st.success(f"Budget for {category} set to ₹{budget:,.2f}")
                        st.rerun()
        
        # Smart budget suggestion
        st.divider()
        st.subheader("🤖 Budget Suggestions")
        
        analyzer = ExpenseAIAnalyzer(user_id)
        if analyzer.transactions and len(analyzer.transactions) > 0:
            # Calculate average spending by category
            df = analyzer.df
            expense_df = df[df['type'] == 'expense'] if 'type' in df.columns else df
            if not expense_df.empty:
                avg_spending = expense_df.groupby('category')['amount'].mean() * 30
                
                st.write("Based on your spending history, here are suggested budgets:")
                
                cols = st.columns(3)
                for i, (category, amount) in enumerate(avg_spending.nlargest(6).items()):
                    with cols[i % 3]:
                        suggested = amount * 1.2
                        st.metric(
                            category,
                            f"₹{suggested:,.0f}",
                            delta=f"₹{amount:,.0f} avg"
                        )
                        if st.button(f"Apply for {category}", key=f"apply_{category}"):
                            if set_budget(user_id, category, suggested, current_month, current_year):
                                st.success(f"Budget set for {category}")
                                st.rerun()
    
    with tab2:
        st.subheader("Savings Goals")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            with st.form("goal_form"):
                goal_name = st.text_input("Goal Name", placeholder="e.g., New Car, Vacation")
                target_amount = st.number_input("Target Amount (₹)", min_value=1.0, step=100.0)
                deadline = st.date_input("Target Date", min_value=date.today())
                
                submitted = st.form_submit_button("Create Goal", use_container_width=True)
                if submitted and goal_name and target_amount > 0:
                    conn = None
                    try:
                        conn = get_db_connection()
                        c = conn.cursor()
                        c.execute("""INSERT INTO goals (user_id, name, target_amount, deadline) 
                                     VALUES (?, ?, ?, ?)""",
                                 (user_id, goal_name, target_amount, deadline))
                        conn.commit()
                        st.success("Goal created successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error creating goal: {e}")
                    finally:
                        if conn:
                            conn.close()
        
        with col2:
            # Goal summary
            conn = None
            try:
                conn = get_db_connection()
                c = conn.cursor()
                c.execute("SELECT * FROM goals WHERE user_id = ?", (user_id,))
                goals = c.fetchall()
                
                if goals:
                    total_target = sum(float(g['target_amount']) for g in goals)
                    total_current = sum(float(g['current_amount']) for g in goals)
                    st.metric("Total Goals Target", f"₹{total_target:,.2f}")
                    st.metric("Total Saved", f"₹{total_current:,.2f}")
                    if total_target > 0:
                        st.progress(total_current/total_target)
            finally:
                if conn:
                    conn.close()
        
        # Display goals
        conn = None
        try:
            conn = get_db_connection()
            c = conn.cursor()
            c.execute("SELECT * FROM goals WHERE user_id = ?", (user_id,))
            goals = c.fetchall()
            
            if goals:
                st.divider()
                st.subheader("Your Goals")
                
                for goal in goals:
                    goal_dict = dict(goal)
                    target = float(goal_dict['target_amount'])
                    current = float(goal_dict['current_amount'])
                    progress = current / target if target > 0 else 0
                    
                    with st.container():
                        col1, col2, col3, col4 = st.columns([3, 2, 2, 1])
                        col1.write(f"**{goal_dict['name']}**")
                        col2.write(f"Target: ₹{target:,.2f}")
                        col3.write(f"Saved: ₹{current:,.2f}")
                        col4.progress(progress)
                        
                        # Add to goal
                        add_amount = st.number_input(
                            f"Add to {goal_dict['name']}",
                            min_value=0.0,
                            step=10.0,
                            key=f"add_{goal_dict['id']}"
                        )
                        if st.button(f"Add", key=f"add_btn_{goal_dict['id']}"):
                            new_amount = current + add_amount
                            try:
                                c.execute("UPDATE goals SET current_amount = ? WHERE id = ?",
                                         (new_amount, goal_dict['id']))
                                conn.commit()
                                st.success(f"Added ₹{add_amount:,.2f} to {goal_dict['name']}")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error updating goal: {e}")
                        
                        st.divider()
            else:
                st.info("No savings goals yet. Create your first goal above!")
        finally:
            if conn:
                conn.close()
    
    with tab3:
        st.subheader("Budget Analysis")
        
        # FIXED: Safe month and year selection
        col1, col2 = st.columns(2)
        with col1:
            # Month selection with safe index
            months_list = list(range(1, 13))
            month_names = [calendar.month_name[m] for m in months_list]
            
            try:
                current_month_index = months_list.index(current_month)
            except ValueError:
                current_month_index = 0
            
            selected_month_name = st.selectbox(
                "Month", 
                month_names,
                index=current_month_index
            )
            analysis_month = months_list[month_names.index(selected_month_name)]
        
        with col2:
            # FIXED: Year selection with extended range and safe index
            year_range = list(range(2020, 2031))
            year_range.sort()
            
            try:
                year_index = year_range.index(current_year)
            except ValueError:
                year_index = 0
            
            analysis_year = st.selectbox(
                "Year", 
                year_range,
                index=year_index
            )
        
        # Get budget status
        status = get_budget_status(user_id, analysis_month, analysis_year)
        
        if status:
            # Summary metrics
            total_budget = sum(s['budget'] for s in status)
            total_spent = sum(s['spent'] for s in status)
            total_remaining = total_budget - total_spent
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Budget", f"₹{total_budget:,.2f}")
            with col2:
                st.metric("Total Spent", f"₹{total_spent:,.2f}")
            with col3:
                st.metric("Remaining", f"₹{total_remaining:,.2f}")
            with col4:
                utilization = (total_spent / total_budget * 100) if total_budget > 0 else 0
                st.metric("Utilization", f"{utilization:.1f}%")
            
            # Detailed budget table
            df_status = pd.DataFrame(status)
            df_status['status_display'] = df_status.apply(
                lambda x: '✅ On Track' if x['remaining'] >= 0 else '⚠️ Exceeded',
                axis=1
            )
            
            st.dataframe(
                df_status[['category', 'budget', 'spent', 'remaining', 'percentage', 'status_display']],
                use_container_width=True,
                hide_index=True,
                column_config={
                    'budget': st.column_config.NumberColumn('Budget', format="₹%.2f"),
                    'spent': st.column_config.NumberColumn('Spent', format="₹%.2f"),
                    'remaining': st.column_config.NumberColumn('Remaining', format="₹%.2f"),
                    'percentage': st.column_config.NumberColumn('Usage %', format="%.1f%%")
                }
            )
            
            # Visualization
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Budget', 
                x=df_status['category'], 
                y=df_status['budget'],
                marker_color='lightblue'
            ))
            fig.add_trace(go.Bar(
                name='Spent', 
                x=df_status['category'], 
                y=df_status['spent'],
                marker_color='coral'
            ))
            
            fig.update_layout(
                title=f'Budget vs Actual - {calendar.month_name[analysis_month]} {analysis_year}',
                barmode='group',
                xaxis_title='Category',
                yaxis_title='Amount (₹)',
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"No budgets set for {calendar.month_name[analysis_month]} {analysis_year}")

def show_transaction_history():
    st.title("📋 Transaction History")
    st.markdown("---")
    
    # FIXED: Safe filter selections
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Month selection with "All Months" option
        months_dict = {0: "All Months"}
        for i in range(1, 13):
            months_dict[i] = calendar.month_name[i]
        months_list = list(months_dict.keys())
        
        selected_month = st.selectbox(
            "Month", 
            months_list,
            format_func=lambda x: months_dict[x],
            index=0
        )
    
    with col2:
        # Year selection with safe index
        current_year = datetime.now().year
        years_list = [current_year - i for i in range(5)]
        years_list.sort()
        
        try:
            year_index = years_list.index(current_year)
        except ValueError:
            year_index = 0
        
        selected_year = st.selectbox("Year", years_list, index=year_index)
    
    with col3:
        categories = ["All Categories","Bank", "Food & Dining", "Shopping", "Transportation", 
                     "Bills & Utilities", "Entertainment", "Healthcare", "Education", 
                     "Salary", "Investment", "Other"]
        selected_category = st.selectbox("Category", categories, index=0)
    
    with col4:
        transaction_type = st.selectbox("Type", ["All", "expense", "income"], index=0)
    
    # Get transactions
    if selected_month == 0:
        month_param = "00"
        month_display = "All Months"
    else:
        month_param = str(selected_month).zfill(2)
        month_display = calendar.month_name[selected_month]
    
    transactions = get_filtered_transactions(
        st.session_state.user_id, 
        month_param, 
        str(selected_year)
    )
    
    # Apply additional filters
    if transactions:
        if selected_category != "All Categories":
            transactions = [t for t in transactions if t['category'] == selected_category]
        
        if transaction_type != "All":
            transactions = [t for t in transactions if t['type'] == transaction_type]
    
    # Display transactions
    if transactions:
        # Summary metrics
        total = sum(float(t['amount']) for t in transactions)
        avg = total / len(transactions) if transactions else 0
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total", f"₹{total:,.2f}")
        col2.metric("Transactions", len(transactions))
        col3.metric("Average", f"₹{avg:,.2f}")
        
        st.divider()
        
        # Export button
        if st.button("📥 Export to CSV", use_container_width=True):
            df = pd.DataFrame([dict(t) for t in transactions])
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"transactions_{selected_year}_{month_param}.csv",
                mime="text/csv"
            )
        
        # Display transactions
        for trans in transactions:
            trans_dict = dict(trans)
            with st.container():
                cols = st.columns([2, 2, 1.5, 1.5, 0.8, 0.8])
                
                # Format date
                try:
                    date_obj = datetime.strptime(trans_dict['date'], '%Y-%m-%d %H:%M:%S')
                    formatted_date = date_obj.strftime('%d %b %Y')
                except:
                    formatted_date = str(trans_dict['date'])[:10]
                
                cols[0].write(formatted_date)
                cols[1].write(f"**{trans_dict['description']}**")
                cols[2].write(f"₹{float(trans_dict['amount']):,.2f}")
                cols[3].write(trans_dict['category'])
                
                # Type badge
                if trans_dict['type'] == 'expense':
                    cols[4].markdown("🔴")
                else:
                    cols[4].markdown("🟢")
                
                # Actions
                if cols[5].button("✏️", key=f"edit_{trans_dict['id']}"):
                    st.session_state.edit_transaction = trans_dict
                    st.session_state.page = 'edit_transaction'
                    st.session_state.return_page = 'history'
                    st.rerun()
                
                st.divider()
    else:
        st.info(f"No transactions found for {month_display} {selected_year}")

def show_ai_insights_page():
    st.title("🤖 Financial Insights")
    st.markdown("---")
    
    user_id = st.session_state.user_id
    analyzer = ExpenseAIAnalyzer(user_id)
    
    if len(analyzer.transactions) < 5:
        st.warning("Add more transactions to unlock insights! Need at least 5 transactions.")
        return
    
    # This is the same as show_ai_dashboard for simplicity
    show_ai_dashboard()

def show_edit_transaction():
    st.title("✏️ Edit Transaction")
    st.markdown("---")
    
    if not st.session_state.edit_transaction:
        st.error("No transaction selected")
        st.session_state.page = st.session_state.return_page
        st.rerun()
    
    trans = st.session_state.edit_transaction
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.form("edit_transaction_form"):
            amount = st.number_input("Amount (₹)", 
                                    value=float(trans['amount']), 
                                    min_value=0.01, 
                                    step=0.01,
                                    format="%.2f")
            
            description = st.text_input("Description", 
                                       value=trans['description'])
            
            categories = ["Food & Dining", "Shopping", "Transportation", 
                         "Bills & Utilities", "Entertainment", "Healthcare", 
                         "Education","Bank", "Other"]
            
            try:
                category_index = categories.index(trans['category']) if trans['category'] in categories else 0
            except:
                category_index = 0
            
            category = st.selectbox("Category", categories, index=category_index)
            
            submitted = st.form_submit_button("Update Transaction", use_container_width=True)
            
            if submitted:
                if update_transaction(trans['id'], amount, description):
                    st.success("Transaction updated successfully!")
                    return_page = st.session_state.return_page
                    st.session_state.edit_transaction = None
                    st.session_state.page = return_page
                    st.rerun()
    
    with col2:
        st.markdown("### Transaction Info")
        st.write(f"**Date:** {str(trans['date'])[:10]}")
        st.write(f"**Original Amount:** ₹{float(trans['amount']):,.2f}")
        
        if st.button("Cancel", use_container_width=True):
            return_page = st.session_state.return_page
            st.session_state.edit_transaction = None
            st.session_state.page = return_page
            st.rerun()

# Main navigation
def main():
    # Sidebar
    with st.sidebar:
        st.title("🤖 Expense Tracker")
        st.markdown("---")
        
        if st.session_state.logged_in:
            st.markdown(f"### 👋 Welcome, **{st.session_state.username}**!")
            st.markdown("---")
            
            # Navigation
            pages = {
                "🏠 Dashboard": "dashboard",
                "➕ Add Transaction": "add_transaction",
                "🤖 Insights": "ai_insights",
                "🎯 Budget Planner": "budget_planner",
                "📋 History": "history"
            }
            
            for label, page in pages.items():
                if st.button(label, use_container_width=True):
                    st.session_state.page = page
                    st.rerun()
            
            st.markdown("---")
            
            # Quick stats in sidebar
            if st.session_state.user_id:
                monthly_transactions = get_monthly_transactions(st.session_state.user_id)
                monthly_total = sum(float(t['amount']) for t in monthly_transactions) if monthly_transactions else 0
                st.metric("This Month", f"₹{monthly_total:,.2f}")
            
            if st.button("🚪 Logout", use_container_width=True):
                for key in ['logged_in', 'username', 'user_id', 'role']:
                    st.session_state[key] = None
                st.session_state.logged_in = False
                st.session_state.page = 'login'
                st.rerun()
        else:
            st.markdown("### Welcome to Expense Manager Pro!")
            st.markdown("Track expenses with powered insights")
            st.markdown("---")
            
            if st.button("🔑 Login", use_container_width=True):
                st.session_state.page = 'login'
                st.rerun()
            if st.button("📝 Sign Up", use_container_width=True):
                st.session_state.page = 'signup'
                st.rerun()
    
    # Main content
    if not st.session_state.logged_in:
        if st.session_state.page == 'login':
            show_login_page()
        elif st.session_state.page == 'signup':
            show_signup_page()
        else:
            show_login_page()
    else:
        if st.session_state.page == 'dashboard':
            show_dashboard()
        elif st.session_state.page == 'add_transaction':
            show_add_transaction_page()
        elif st.session_state.page == 'ai_insights':
            show_ai_insights_page()
        elif st.session_state.page == 'budget_planner':
            show_budget_planner()
        elif st.session_state.page == 'history':
            show_transaction_history()
        elif st.session_state.page == 'edit_transaction':
            show_edit_transaction()
        else:
            show_dashboard()

if __name__ == "__main__":
    main()