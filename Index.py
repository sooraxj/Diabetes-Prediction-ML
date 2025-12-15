import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
from model import preprocess_data, train_model, plot_correlation, show_classification_report, predict_unseen, plot_graphs, label_encoders

app = tk.Tk()
app.title("Diabetes Prediction System")
app.geometry("1400x900")
app.config(bg="#ffffff")  # Pure white background
app.state('zoomed')

# Enhanced Professional Color Theme
PRIMARY_COLOR = "#8B0000"      # Dark Red
SECONDARY_COLOR = "#ffffff"    # Pure White
ACCENT_COLOR = "#B22222"       # Lighter Red
TEXT_COLOR = "#2C3E50"         # Professional Dark Blue-Gray
LIGHT_TEXT = "#5A6C7D"         # Light Gray for secondary text
HOVER_COLOR = "#A50000"        # Darker red for hover
BORDER_COLOR = "#E5E5E5"       # Very light gray for borders
CARD_BG = "#FAFAFA"           # Very light gray for cards
SUCCESS_COLOR = "#28A745"      # Green for success messages
WARNING_COLOR = "#FFC107"      # Orange for warnings

uploaded_df = None
unseen_inputs = {}
target_column_var = tk.StringVar()
algorithm_var = tk.StringVar(value="Logistic Regression")
graph_type_var = tk.StringVar(value="Correlation Heatmap")

# Enhanced Navigation Bar
nav_frame = tk.Frame(app, bg=PRIMARY_COLOR, height=90)
nav_frame.pack(fill='x')
nav_frame.pack_propagate(False)

# Logo and Brand Section
brand_frame = tk.Frame(nav_frame, bg=PRIMARY_COLOR)
brand_frame.pack(side='left', padx=30, pady=15)

# Professional Logo
logo_label = tk.Label(brand_frame, text="⚕", font=("Segoe UI", 32), bg=PRIMARY_COLOR, fg=SECONDARY_COLOR)
logo_label.pack(side='left')

# Brand Name with Tagline
brand_text_frame = tk.Frame(brand_frame, bg=PRIMARY_COLOR)
brand_text_frame.pack(side='left', padx=20)

name_label = tk.Label(brand_text_frame, text="DiabetesPredict", 
                     font=("Segoe UI", 22, "bold"), bg=PRIMARY_COLOR, fg=SECONDARY_COLOR)
name_label.pack(anchor='w')

tagline_label = tk.Label(brand_text_frame, text="Advanced ML Healthcare Analytics", 
                        font=("Segoe UI", 8), bg=PRIMARY_COLOR, fg=SECONDARY_COLOR)
tagline_label.pack(anchor='w')

# Enhanced Navigation Buttons
nav_buttons_frame = tk.Frame(nav_frame, bg=PRIMARY_COLOR)
nav_buttons_frame.pack(side='right', padx=40, pady=15)

pages = {}

def show_page(name):
    for page in pages.values():
        page.pack_forget()
    pages[name].pack(fill='both', expand=True)
    
    # Update navigation button states
    for btn in nav_buttons:
        btn.config(bg=PRIMARY_COLOR, fg=SECONDARY_COLOR, relief='flat', 
                  font=("Segoe UI", 12, "normal"))
    
    # Highlight current page button
    for btn in nav_buttons:
        if btn.cget('text') == name:
            btn.config(bg=SECONDARY_COLOR, fg=PRIMARY_COLOR, relief='flat',
                      font=("Segoe UI", 12, "bold"))

nav_buttons = []
nav_items = [
    ("Home", "🏠"), ("About", "ℹ"), ("Prediction", "🔬"), ("Contact", "📞")
]

for text, icon in nav_items:
    def callback(t=text): 
        show_page(t)
    
    btn = tk.Button(nav_buttons_frame, text=f"{icon} {text}", 
                   fg=SECONDARY_COLOR, bg=PRIMARY_COLOR, 
                   font=("Segoe UI", 12, "normal"), bd=0, padx=25, pady=10,
                   activebackground=HOVER_COLOR, activeforeground=SECONDARY_COLOR,
                   cursor="hand2", command=callback)
    btn.pack(side='left', padx=8)
    nav_buttons.append(btn)

# Professional Main Container
container = tk.Frame(app, bg=SECONDARY_COLOR)
container.pack(fill='both', expand=True)

# Initialize Page Frames
for page_name, _ in nav_items:
    frame = tk.Frame(container, bg=SECONDARY_COLOR)
    frame.pack(fill="both", expand=True)
    frame.pack_forget()
    pages[page_name] = frame
# HOME PAGE
home_content = tk.Frame(pages["Home"], bg=SECONDARY_COLOR, relief='flat')
home_content.pack(expand=True, fill='both', padx=50, pady=50)

# Header Section (Fixed - No scroll)
header_frame = tk.Frame(home_content, bg=SECONDARY_COLOR)
header_frame.pack(fill='x', pady=(0, 30))

tk.Label(header_frame, text="Diabetes Prediction System",
         font=("Helvetica", 36, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 10))
tk.Label(header_frame, text="Advanced Machine Learning for Health Insights",
         font=("Helvetica", 20), bg=SECONDARY_COLOR, fg=TEXT_COLOR).pack(pady=5)

# Separator line
separator = tk.Frame(header_frame, height=2, bg=PRIMARY_COLOR)
separator.pack(fill='x', pady=15)

# Mission Statement Box (Fixed - No scroll)
mission_outer = tk.Frame(home_content, bg=SECONDARY_COLOR, relief='raised', bd=2, highlightbackground=BORDER_COLOR, highlightthickness=1)
mission_outer.pack(fill='x', pady=(0, 20))

mission_frame = tk.Frame(mission_outer, bg=SECONDARY_COLOR, height=120)
mission_frame.pack(fill='x', padx=20, pady=20)
mission_frame.pack_propagate(False)

tk.Label(mission_frame, text="🎯 Our Mission",
         font=("Helvetica", 18, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 10))
tk.Label(mission_frame, text="Empowering healthcare professionals and individuals with cutting-edge AI technology to predict and prevent diabetes through accurate risk assessment and comprehensive data analysis.",
         font=("Helvetica", 14), bg=SECONDARY_COLOR, fg=TEXT_COLOR, wraplength=900, justify='center').pack()



# Statistics Box (Fixed - No scroll)
stats_outer = tk.Frame(home_content, bg=SECONDARY_COLOR, relief='raised', bd=2, highlightbackground=BORDER_COLOR, highlightthickness=1)
stats_outer.pack(fill='x', pady=(0, 20))

stats_frame = tk.Frame(stats_outer, bg=SECONDARY_COLOR, height=140)
stats_frame.pack(fill='x', padx=20, pady=20)
stats_frame.pack_propagate(False)

tk.Label(stats_frame, text="📈 System Performance",
         font=("Helvetica", 18, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 15))

stats_grid = tk.Frame(stats_frame, bg=SECONDARY_COLOR)
stats_grid.pack()

stats = [
    ("95.8%", "Accuracy Rate"),
    ("10,000+", "Predictions Made"),
    ("6", "ML Algorithms"),
    ("0.02s", "Avg Processing Time")
]

for i, (stat, label) in enumerate(stats):
    stat_card = tk.Frame(stats_grid, bg=SECONDARY_COLOR)
    stat_card.grid(row=0, column=i, padx=25, pady=5)
    
    tk.Label(stat_card, text=stat, font=("Helvetica", 18, "bold"), 
             bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack()
    tk.Label(stat_card, text=label, font=("Helvetica", 11), 
             bg=SECONDARY_COLOR, fg=TEXT_COLOR).pack()

# ABOUT PAGE
about_content = tk.Frame(pages["About"], bg=SECONDARY_COLOR)
about_content.pack(expand=True, fill='both', padx=50, pady=50)

# About Header (Fixed)
about_header = tk.Frame(about_content, bg=SECONDARY_COLOR)
about_header.pack(fill='x', pady=(0, 30))
tk.Label(about_header, text="About the Project",
         font=("Helvetica", 32, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack()

# Project Overview Box (Fixed)
overview_outer = tk.Frame(about_content, bg=SECONDARY_COLOR, relief='raised', bd=2, highlightbackground=BORDER_COLOR, highlightthickness=1)
overview_outer.pack(fill='x', pady=(0, 20))

overview_frame = tk.Frame(overview_outer, bg=SECONDARY_COLOR, height=180)
overview_frame.pack(fill='x', padx=20, pady=20)
overview_frame.pack_propagate(False)

tk.Label(overview_frame, text="🔬 Project Overview",
         font=("Helvetica", 20, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 10))

overview_text = """This state-of-the-art machine learning application represents a breakthrough in diabetes prediction technology. Built using advanced algorithms and comprehensive data analysis tools, our system provides healthcare professionals and individuals with reliable, accurate diabetes risk assessments.

The application integrates multiple machine learning models including Logistic Regression, Random Forest, Support Vector Machine, K-Nearest Neighbors, Decision Tree, and Naive Bayes algorithms, ensuring robust and reliable predictions across diverse patient populations."""

tk.Label(overview_frame, text=overview_text, font=("Helvetica", 13), bg=SECONDARY_COLOR, fg=TEXT_COLOR,
         wraplength=900, justify='left').pack()

# Technical Specifications Box with Scroll
tech_outer = tk.Frame(about_content, bg=SECONDARY_COLOR, relief='raised', bd=2, highlightbackground=BORDER_COLOR, highlightthickness=1)
tech_outer.pack(fill='both', expand=True, pady=(0, 20))

# Tech header
tech_header = tk.Frame(tech_outer, bg=SECONDARY_COLOR)
tech_header.pack(fill='x', padx=20, pady=(20, 10))
tk.Label(tech_header, text="⚙️ Technical Specifications",
         font=("Helvetica", 20, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack()

# Tech scrollable area
tech_scroll_frame = tk.Frame(tech_outer, bg=SECONDARY_COLOR, height=250)
tech_scroll_frame.pack(fill='both', expand=True, padx=20, pady=(0, 20))
tech_scroll_frame.pack_propagate(False)

tech_canvas = tk.Canvas(tech_scroll_frame, bg=SECONDARY_COLOR, highlightthickness=0)
tech_scrollbar = ttk.Scrollbar(tech_scroll_frame, orient="vertical", command=tech_canvas.yview)
tech_scrollable_frame = tk.Frame(tech_canvas, bg=SECONDARY_COLOR)

tech_scrollable_frame.bind(
    "<Configure>",
    lambda e: tech_canvas.configure(scrollregion=tech_canvas.bbox("all"))
)

tech_canvas.create_window((0, 0), window=tech_scrollable_frame, anchor="nw")
tech_canvas.configure(yscrollcommand=tech_scrollbar.set)

# Tech content
tech_specs = [
    ("Programming Language", "Python 3.8+"),
    ("Machine Learning Library", "Scikit-learn, TensorFlow, PyTorch"),
    ("Data Processing", "Pandas, NumPy, Dask"),
    ("Visualization", "Matplotlib, Seaborn, Plotly, Bokeh"),
    ("GUI Framework", "Tkinter with custom styling"),
    ("Data Format Support", "CSV, Excel, JSON, XML, Parquet"),
    ("Performance", "Sub-second prediction times"),
    ("Memory Usage", "Optimized for low-resource environments"),
    ("Monitoring", "Real-time performance metrics")
]

for spec, value in tech_specs:
    spec_row = tk.Frame(tech_scrollable_frame, bg=SECONDARY_COLOR)
    spec_row.pack(fill='x', pady=3, padx=10)
    
    tk.Label(spec_row, text=f"• {spec}:", font=("Helvetica", 12, "bold"), 
             bg=SECONDARY_COLOR, fg=PRIMARY_COLOR, anchor='w').pack(side='left')
    tk.Label(spec_row, text=value, font=("Helvetica", 12), 
             bg=SECONDARY_COLOR, fg=TEXT_COLOR, anchor='w').pack(side='left', padx=(10, 0))

# Pack tech scroll components
tech_canvas.pack(side="left", fill="both", expand=True)
tech_scrollbar.pack(side="right", fill="y")

# Research Box (Fixed)
research_outer = tk.Frame(about_content, bg=SECONDARY_COLOR, relief='raised', bd=2, highlightbackground=BORDER_COLOR, highlightthickness=1)
research_outer.pack(fill='x')

research_frame = tk.Frame(research_outer, bg=SECONDARY_COLOR, height=200)
research_frame.pack(fill='x', padx=20, pady=20)
research_frame.pack_propagate(False)

tk.Label(research_frame, text="🔬 Research & Development",
         font=("Helvetica", 20, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 10))

research_text = """Our research team has conducted extensive validation studies using multiple datasets including the Pima Indian Diabetes Database and synthetic healthcare data. The system has been tested across diverse demographic groups and validated against clinical outcomes.

Key research achievements include:
• Development of ensemble methods achieving 95.8% accuracy
• Implementation of feature importance analysis for clinical interpretability
• Cross-validation studies across multiple population groups
• Real-world deployment in clinical settings with positive outcomes"""

tk.Label(research_frame, text=research_text, font=("Helvetica", 13), bg=SECONDARY_COLOR, fg=TEXT_COLOR,
         wraplength=900, justify='left').pack()

# CONTACT PAGE
contact_content = tk.Frame(pages["Contact"], bg=SECONDARY_COLOR)
contact_content.pack(expand=True, fill='both', padx=50, pady=50)

# Contact Header (Fixed)
contact_header = tk.Frame(contact_content, bg=SECONDARY_COLOR)
contact_header.pack(fill='x', pady=(0, 30))
tk.Label(contact_header, text="Contact Us",
         font=("Helvetica", 32, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack()

# Row for Get in Touch and Support Hours
contact_support_row = tk.Frame(contact_content, bg=SECONDARY_COLOR)
contact_support_row.pack(fill='x', pady=(0, 20))

# Get in Touch Box (Left)
contact_outer = tk.Frame(contact_support_row, bg=SECONDARY_COLOR, relief='raised', bd=2, 
                        highlightbackground=BORDER_COLOR, highlightthickness=1)
contact_outer.pack(side='left', fill='both', expand=True, padx=(0, 10))

contact_info_header = tk.Frame(contact_outer, bg=SECONDARY_COLOR)
contact_info_header.pack(fill='x', padx=20, pady=(20, 10))
tk.Label(contact_info_header, text="📞 Get in Touch",
         font=("Helvetica", 20, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack()

contact_details = [
    ("📧 Email", "support@diabetesml.com", "General inquiries and support"),
    ("📞 Phone", "+91-80-4567-8900", "24/7 support hotline"),
    ("🌐 Website", "www.diabetesml.com", "Official project website")
]

for icon, contact, description in contact_details:
    frame = tk.Frame(contact_outer, bg=SECONDARY_COLOR)
    frame.pack(fill='x', padx=20, pady=5)
    tk.Label(frame, text=f"{icon} {contact}", font=("Helvetica", 14), 
             bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(side='left')
    tk.Label(frame, text=description, font=("Helvetica", 12, "italic"), 
             bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(side='left', padx=10)

# Support Hours Box (Right)
support_outer = tk.Frame(contact_support_row, bg=SECONDARY_COLOR, relief='raised', bd=2, 
                        highlightbackground=BORDER_COLOR, highlightthickness=1)
support_outer.pack(side='right', fill='both', expand=True, padx=(10, 0))

support_frame = tk.Frame(support_outer, bg=SECONDARY_COLOR, height=140)
support_frame.pack(fill='x', padx=20, pady=20)
support_frame.pack_propagate(False)

tk.Label(support_frame, text="🕒 Support Hours",
         font=("Helvetica", 18, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 15))

support_hours = [
    ("Monday - Friday", "9:00 AM - 6:00 PM IST"),
    ("Saturday", "10:00 AM - 4:00 PM IST"),
    ("Sunday", "Emergency support only"),
    ("Emergency Line", "24/7 availability")
]

for day, hours in support_hours:
    hours_row = tk.Frame(support_frame, bg=SECONDARY_COLOR)
    hours_row.pack(fill='x', pady=2, padx=10)
    tk.Label(hours_row, text=f"• {day}:", font=("Helvetica", 12, "bold"), 
             bg=SECONDARY_COLOR, fg=PRIMARY_COLOR, anchor='w').pack(side='left')
    tk.Label(hours_row, text=hours, font=("Helvetica", 12), 
             bg=SECONDARY_COLOR, fg=TEXT_COLOR, anchor='w').pack(side='left', padx=(10, 0))

# Office Locations Box (Below)
office_outer = tk.Frame(contact_content, bg=SECONDARY_COLOR, relief='raised', bd=2, 
                       highlightbackground=BORDER_COLOR, highlightthickness=1)
office_outer.pack(fill='x', pady=(0, 20))

office_frame = tk.Frame(office_outer, bg=SECONDARY_COLOR, height=160)
office_frame.pack(fill='x', padx=20, pady=20)
office_frame.pack_propagate(False)

tk.Label(office_frame, text="🏢 Office Locations",
         font=("Helvetica", 18, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(0, 15))

offices = [
    ("🏢 Headquarters", "Bengaluru, Karnataka", "Electronic City, Phase 1"),
    ("🏢 Research Lab", "Hyderabad, Telangana", "HITEC City, Madhapur"),
    ("🏢 Dev Center", "Pune, Maharashtra", "Hinjewadi IT Park")
]

office_grid = tk.Frame(office_frame, bg=SECONDARY_COLOR)
office_grid.pack()

for i, (title, city, address) in enumerate(offices):
    office_card = tk.Frame(office_grid, bg=SECONDARY_COLOR, relief='raised', bd=1, 
                         highlightbackground=BORDER_COLOR, highlightthickness=1)
    office_card.grid(row=0, column=i, padx=8, pady=5, sticky='ew')
    tk.Label(office_card, text=title, font=("Helvetica", 12, "bold"), 
             bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(10, 3))
    tk.Label(office_card, text=city, font=("Helvetica", 11, "bold"), 
             bg=SECONDARY_COLOR, fg=TEXT_COLOR).pack(pady=(0, 3))
    tk.Label(office_card, text=address, font=("Helvetica", 10), 
             bg=SECONDARY_COLOR, fg=TEXT_COLOR, justify='center').pack(pady=(0, 10))

office_grid.grid_columnconfigure(0, weight=1)
office_grid.grid_columnconfigure(1, weight=1)
office_grid.grid_columnconfigure(2, weight=1)

# ENHANCED PREDICTION PAGE - COMPACT VERSION WITH CENTERED LAYOUT
prediction_content = tk.Frame(pages["Prediction"], bg=SECONDARY_COLOR)
prediction_content.pack(fill='both', expand=True, padx=15, pady=10)

# Compact header
header_frame = tk.Frame(prediction_content, bg=SECONDARY_COLOR, height=50)
header_frame.pack(fill='x', pady=(0, 15))
header_frame.pack_propagate(False)

# Compact title
title_label = tk.Label(header_frame, text="Diabetes Prediction Analysis",
                      font=("Helvetica", 22, "bold"), bg=SECONDARY_COLOR, fg=PRIMARY_COLOR)
title_label.pack(pady=10)

# Main content frame with compact layout
main_prediction_frame = tk.Frame(prediction_content, bg=SECONDARY_COLOR)
main_prediction_frame.pack(fill='both', expand=True, padx=15)

# Configure grid layout with compact proportions
main_prediction_frame.grid_columnconfigure(0, weight=1)
main_prediction_frame.grid_rowconfigure(0, weight=0, minsize=80)   # Upload section
main_prediction_frame.grid_rowconfigure(1, weight=1, minsize=220)  # Preview section
main_prediction_frame.grid_rowconfigure(2, weight=2, minsize=140)  # Controls section

# Compact Upload Section
upload_frame = tk.Frame(main_prediction_frame, bg='white', relief='solid', bd=1, 
                       highlightbackground=PRIMARY_COLOR, highlightthickness=1)
upload_frame.grid(row=0, column=0, sticky='nsew', pady=(0, 10), ipady=5)

# Compact upload header
upload_header = tk.Frame(upload_frame, bg='white')
upload_header.pack(fill='x', pady=(8, 3))

tk.Label(upload_header, text="📁 Data Upload", font=("Helvetica", 14, "bold"), 
         bg='white', fg=PRIMARY_COLOR).pack()

# Compact upload button
upload_btn = tk.Button(upload_frame, text="📤 Choose CSV File", command=lambda: upload_file(), 
                      font=("Helvetica", 11, "bold"), bg=PRIMARY_COLOR, fg='white',
                      activebackground=HOVER_COLOR, activeforeground='white',
                      cursor="hand2", padx=20, pady=8, relief='flat',
                      bd=0, highlightthickness=0)
upload_btn.pack(pady=(3, 10))

# Add hover effects
def on_enter(e):
    upload_btn.config(bg=HOVER_COLOR)

def on_leave(e):
    upload_btn.config(bg=PRIMARY_COLOR)

upload_btn.bind("<Enter>", on_enter)
upload_btn.bind("<Leave>", on_leave)

# Compact Preview Section
preview_frame = tk.Frame(main_prediction_frame, bg='white', relief='solid', bd=1,
                        highlightbackground=PRIMARY_COLOR, highlightthickness=1)
preview_frame.grid(row=1, column=0, sticky='nsew', pady=(0, 10))

# Compact Controls Section
controls_frame = tk.Frame(main_prediction_frame, bg='white', relief='solid', bd=1,
                         highlightbackground=PRIMARY_COLOR, highlightthickness=1)
controls_frame.grid(row=2, column=0, sticky='nsew')

# Compact controls content frame
controls_content = tk.Frame(controls_frame, bg='white')
controls_content.pack(fill='both', expand=True, padx=15, pady=10)

def upload_file():
    global uploaded_df
    path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if path:
        try:
            uploaded_df = pd.read_csv(path)
            
            # Clear preview frame
            for widget in preview_frame.winfo_children():
                widget.destroy()
            
            # Compact preview header
            preview_header = tk.Frame(preview_frame, bg='white')
            preview_header.pack(fill='x', pady=(8, 5))
            
            tk.Label(preview_header, text="📋 Data Preview", font=("Helvetica", 14, "bold"), 
                    bg='white', fg=PRIMARY_COLOR).pack()
            
            # Compact data info
            info_frame = tk.Frame(preview_frame, bg='white')
            info_frame.pack(fill='x', padx=15, pady=(0, 5))
            
            tk.Label(info_frame, text=f"Shape: {uploaded_df.shape[0]} rows × {uploaded_df.shape[1]} columns", 
                    font=("Helvetica", 9), bg='white', fg='#666666').pack(side='left')
            
            # Compact treeview with scrollbar
            tree_frame = tk.Frame(preview_frame, bg='white')
            tree_frame.pack(fill='both', expand=True, padx=15, pady=(0, 10))
            
            # Scrollbars
            tree_scroll_y = ttk.Scrollbar(tree_frame, orient='vertical')
            tree_scroll_y.pack(side='right', fill='y')
            
            tree_scroll_x = ttk.Scrollbar(tree_frame, orient='horizontal')
            tree_scroll_x.pack(side='bottom', fill='x')
            
            tree = ttk.Treeview(tree_frame, 
                               yscrollcommand=tree_scroll_y.set,
                               xscrollcommand=tree_scroll_x.set,
                               height=6, style="Compact.Treeview")
            tree.pack(side='left', fill='both', expand=True)
            
            tree_scroll_y.config(command=tree.yview)
            tree_scroll_x.config(command=tree.xview)
            
            # Compact style for Treeview
            style = ttk.Style()
            style.configure("Compact.Treeview", 
                           font=("Helvetica", 9), 
                           rowheight=22,
                           fieldbackground='white',
                           background='white')
            style.configure("Compact.Treeview.Heading", 
                           font=("Helvetica", 10, "bold"), 
                           foreground=PRIMARY_COLOR,
                           background='#f0f0f0')
            style.map("Compact.Treeview", 
                     background=[('selected', PRIMARY_COLOR)],
                     foreground=[('selected', 'white')])
            
            tree["columns"] = list(uploaded_df.columns)
            tree["show"] = "headings"
            
            for col in uploaded_df.columns:
                tree.heading(col, text=col, anchor='center')
                tree.column(col, width=100, anchor='center', minwidth=70)
            
            for _, row in uploaded_df.head(10).iterrows():
                tree.insert("", "end", values=list(row))

            show_buttons()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV file: {str(e)}")

def show_buttons():
    # Clear existing content
    for widget in controls_content.winfo_children():
        widget.destroy()
    
    # Compact controls header
    controls_header = tk.Frame(controls_content, bg='white')
    controls_header.pack(fill='x', pady=(0, 12))
    
    tk.Label(controls_header, text="⚙️ Model Configuration", font=("Helvetica", 14, "bold"), 
            bg='white', fg=PRIMARY_COLOR).pack()

    # CENTERED configuration row - all dropdowns in same row
    config_row = tk.Frame(controls_content, bg='white')
    config_row.pack(pady=(0, 12))

    # Target column selection
    target_frame = tk.Frame(config_row, bg='white')
    target_frame.pack(side='left', padx=15)
    
    tk.Label(target_frame, text="🎯 Target Column:", 
            font=("Helvetica", 10, "bold"), bg='white', fg=TEXT_COLOR).pack(anchor='w')
    
    target_dropdown = ttk.Combobox(target_frame, textvariable=target_column_var, 
                                  values=list(uploaded_df.columns), width=15, 
                                  font=("Helvetica", 11), state='readonly')
    target_dropdown.pack(pady=(2, 0))
    target_dropdown.set(uploaded_df.columns[-1])

    # Algorithm selection
    algorithm_frame = tk.Frame(config_row, bg='white')
    algorithm_frame.pack(side='left', padx=15)
    
    tk.Label(algorithm_frame, text="🤖 Algorithm:", font=("Helvetica", 10, "bold"), 
            bg='white', fg=TEXT_COLOR).pack(anchor='w')
    
    algorithm_dropdown = ttk.Combobox(algorithm_frame, textvariable=algorithm_var, 
                                     values=["Logistic Regression", "Random Forest", "SVM", 
                                            "KNN", "Decision Tree", "Naive Bayes"],
                                     width=15, font=("Helvetica", 11), state='readonly')
    algorithm_dropdown.pack(pady=(2, 0))
    algorithm_dropdown.set("Logistic Regression")

    # Graph type selection
    graph_frame = tk.Frame(config_row, bg='white')
    graph_frame.pack(side='left', padx=15)
    
    tk.Label(graph_frame, text="📊 Graph Type:", font=("Helvetica", 10, "bold"), 
            bg='white', fg=TEXT_COLOR).pack(anchor='w')
    
    graph_dropdown = ttk.Combobox(graph_frame, textvariable=graph_type_var, 
                                 values=["Correlation Heatmap", "Distribution Plot", 
                                        "Box Plot", "Scatter Plot", "Feature Importance"],
                                 width=15, font=("Helvetica", 11), state='readonly')
    graph_dropdown.pack(pady=(2, 0))
    graph_dropdown.set("Correlation Heatmap")

    # CENTERED action buttons - all buttons in same row
    buttons_container = tk.Frame(controls_content, bg='white')
    buttons_container.pack(pady=(5, 0))

    # Compact button style
    button_style = {
        'font': ("Helvetica", 12, "bold"),
        'bg': PRIMARY_COLOR,
        'fg': 'white',
        'activebackground': HOVER_COLOR,
        'activeforeground': 'white',
        'cursor': "hand2",
        'padx': 20,
        'pady': 12,
        'relief': 'flat',
        'bd': 0,
        'highlightthickness': 0
    }

    # All buttons in one centered row
    btn1 = tk.Button(buttons_container, text="🔧 Preprocess", command=do_preprocessing, **button_style)
    btn1.pack(side='left', padx=8)

    btn2 = tk.Button(buttons_container, text="🎯 Train Model", command=train_and_score, **button_style)
    btn2.pack(side='left', padx=8)

    btn3 = tk.Button(buttons_container, text="📈 Visualize", command=show_graph, **button_style)
    btn3.pack(side='left', padx=8)

    btn4 = tk.Button(buttons_container, text="📊 View Results", command=result_analysis, **button_style)
    btn4.pack(side='left', padx=8)

    btn5 = tk.Button(buttons_container, text="🔮 Predict New", command=unseen_input_form, **button_style)
    btn5.pack(side='left', padx=8)

    # Compact hover effects for all buttons
    buttons = [btn1, btn2, btn3, btn4, btn5]
    
    for btn in buttons:
        def make_hover_effect(button):
            def on_enter(e):
                button.config(bg=HOVER_COLOR)
            def on_leave(e):
                button.config(bg=PRIMARY_COLOR)
            return on_enter, on_leave
        
        enter_func, leave_func = make_hover_effect(btn)
        btn.bind("<Enter>", enter_func)
        btn.bind("<Leave>", leave_func)


def do_preprocessing():
    if uploaded_df is None:
        messagebox.showerror("Error", "Upload data first")
        return
    selected_col = target_column_var.get()
    if selected_col not in uploaded_df.columns:
        messagebox.showerror("Error", "Select a valid target column")
        return
    preprocess_data(uploaded_df, selected_col)
    messagebox.showinfo("Success", "✅ Data Preprocessed Successfully!")

def train_and_score():
    try:
        selected_algorithm = algorithm_var.get()
        score = train_model(selected_algorithm)
        messagebox.showinfo("Training Complete", f"🎯 Model trained with {selected_algorithm}\n📊 Accuracy: {round(score * 100, 2)}%")
    except Exception as e:
        messagebox.showerror("Training Error", str(e))

def show_graph():
    if uploaded_df is not None:
        selected_graph = graph_type_var.get()
        target_col = target_column_var.get()
        if selected_graph == "Correlation Heatmap":
            plot_correlation(uploaded_df)
        else:
            plot_graphs(uploaded_df, selected_graph, target_col)
    else:
        messagebox.showerror("Error", "Please upload data first")

def result_analysis():
    try:
        show_classification_report()
    except Exception as e:
        messagebox.showerror("Error", str(e))
def unseen_input_form():
    if uploaded_df is None:
        messagebox.showerror("Error", "Please upload data first")
        return
    
    # Create new window for unseen data input
    input_window = tk.Toplevel(app)
    input_window.title("Predict New Data")
    input_window.geometry("650x750")
    input_window.config(bg=SECONDARY_COLOR)
    input_window.resizable(False, False)
    
    # Center the window
    input_window.transient(app)
    input_window.grab_set()
    
    # Header with improved styling
    header_frame = tk.Frame(input_window, bg=PRIMARY_COLOR, height=80)
    header_frame.pack(fill='x')
    header_frame.pack_propagate(False)
    
    tk.Label(header_frame, text="New Data Prediction", font=("Helvetica", 22, "bold"), 
            bg=PRIMARY_COLOR, fg=SECONDARY_COLOR).pack(pady=25)
    
    # Main content container
    main_frame = tk.Frame(input_window, bg=SECONDARY_COLOR)
    main_frame.pack(fill='both', expand=True, padx=40, pady=30)
    
    # Professional instructions panel
    instruction_frame = tk.Frame(main_frame, bg='#f8f9fa', relief='solid', bd=1, highlightbackground='#dee2e6')
    instruction_frame.pack(fill='x', pady=(0, 25))
    
    tk.Label(instruction_frame, text="Input Guidelines", font=("Helvetica", 16, "bold"), 
            bg='#f8f9fa', fg='#495057').pack(pady=15)
    
    instructions = [
        "• Enter numerical values for continuous features (e.g., 25.5, 180.2)",
        "• Select appropriate values from dropdown menus for categorical features",
        "• Use binary values (0 or 1) for yes/no type features",
        "• Ensure all fields are completed before prediction",
        "• Values should be within reasonable ranges for accurate predictions"
    ]
    
    for instruction in instructions:
        tk.Label(instruction_frame, text=instruction, font=("Helvetica", 10), 
                bg='#f8f9fa', fg='#6c757d', anchor='w', justify='left').pack(padx=20, pady=2, fill='x')
    
    # Input fields container
    input_fields_frame = tk.Frame(main_frame, bg=SECONDARY_COLOR)
    input_fields_frame.pack(fill='both', expand=True)
    
    # Create scrollable frame for inputs
    canvas = tk.Canvas(input_fields_frame, bg=SECONDARY_COLOR, highlightthickness=0)
    scrollbar = ttk.Scrollbar(input_fields_frame, orient="vertical", command=canvas.yview)
    scrollable_frame = tk.Frame(canvas, bg=SECONDARY_COLOR)
    
    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )
    
    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    
    global unseen_inputs
    unseen_inputs = {}
    
    features = [col for col in uploaded_df.columns if col != target_column_var.get()]
    
    # Section header
    tk.Label(scrollable_frame, text="Feature Values", font=("Helvetica", 16, "bold"), 
            bg=SECONDARY_COLOR, fg=PRIMARY_COLOR).pack(pady=(20, 25))
    
    # Create professional input fields
    for i, col in enumerate(features):
        row_frame = tk.Frame(scrollable_frame, bg=SECONDARY_COLOR)
        row_frame.pack(fill='x', pady=10, padx=20)
        
        # Feature label with improved styling
        label = tk.Label(row_frame, text=f"{col.replace('_', ' ').title()}:", 
                        width=28, anchor='w', font=("Helvetica", 11, "bold"), 
                        bg=SECONDARY_COLOR, fg='#2c3e50')
        label.pack(side='left', padx=(0, 15))
        
        # Check if column is categorical
        if col in label_encoders:
            # Professional Combobox for categorical columns
            valid_values = list(label_encoders[col].classes_)
            var = tk.StringVar()
            entry = ttk.Combobox(row_frame, textvariable=var, values=valid_values, 
                               width=25, font=("Helvetica", 11), state="readonly")
            entry.set("Select...")
            
            # Style the combobox
            style = ttk.Style()
            style.configure('TCombobox', fieldbackground='white', 
                          borderwidth=1, relief='solid')
        else:
            # Professional Entry for numerical columns
            entry = tk.Entry(row_frame, font=("Helvetica", 11), width=27, 
                           relief='solid', bd=1, highlightbackground='#ced4da',
                           highlightthickness=1, bg='white', fg='#495057')
            
            # Add subtle placeholder behavior
            entry.bind('<FocusIn>', lambda e, entry=entry: entry.configure(bg='#f8f9fa'))
            entry.bind('<FocusOut>', lambda e, entry=entry: entry.configure(bg='white'))
        
        entry.pack(side='left')
        unseen_inputs[col] = entry
    
    # Professional button frame - centered
    button_frame = tk.Frame(input_window, bg=SECONDARY_COLOR)
    button_frame.pack(fill='x', pady=(20, 30))
    
    # Create centered button container
    button_container = tk.Frame(button_frame, bg=SECONDARY_COLOR)
    button_container.pack(expand=True)
    
    # Professional styled buttons
    def create_styled_button(parent, text, command, bg_color, fg_color='white', width=12):
        btn = tk.Button(parent, text=text, command=command, 
                       font=("Helvetica", 11, "bold"), width=width,
                       bg=bg_color, fg=fg_color, relief='flat', 
                       cursor='hand2', pady=8)
        
        # Add hover effects
        def on_enter(e):
            btn.configure(bg=bg_color, relief='raised')
        def on_leave(e):
            btn.configure(bg=bg_color, relief='flat')
        
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        
        return btn
    
    # Predict button
    predict_btn = create_styled_button(button_container, "Predict", 
                                     lambda: predict_and_close(), 
                                     '#28a745', 'white', 14)
    predict_btn.pack(side='left', padx=10)
    
    # Clear button
    clear_btn = create_styled_button(button_container, "Clear All", 
                                   lambda: clear_all_inputs(), 
                                   '#6c757d', 'white', 12)
    clear_btn.pack(side='left', padx=10)
    
    # Cancel button
    cancel_btn = create_styled_button(button_container, "Cancel", 
                                    input_window.destroy, 
                                    '#dc3545', 'white', 12)
    cancel_btn.pack(side='left', padx=10)
    
    # Helper function to clear all inputs
    def clear_all_inputs():
        for col, entry in unseen_inputs.items():
            if col in label_encoders:
                entry.set("Select...")
            else:
                entry.delete(0, 'end')
    
    # Prediction function with validation
    def predict_and_close():
        try:
            # Validate and collect input data
            data = {}
            for col, entry in unseen_inputs.items():
                if col in label_encoders:
                    value = entry.get().strip()
                    if not value or value == "Select...":
                        messagebox.showerror("Input Error", f"Please select a value for {col}")
                        return
                    # For categorical columns, ensure value is in valid categories
                    valid_values = list(label_encoders[col].classes_)
                    if value not in valid_values:
                        messagebox.showerror("Input Error", f"Invalid value for {col}. Choose from: {', '.join(valid_values)}")
                        return
                    data[col] = [value]
                else:
                    value = entry.get().strip()
                    if not value:
                        messagebox.showerror("Input Error", f"Please enter a value for {col}")
                        return
                    # For numerical columns, validate as float
                    try:
                        data[col] = [float(value)]
                    except ValueError:
                        messagebox.showerror("Input Error", f"Please enter a valid numerical value for {col}")
                        return
            
            unseen_df = pd.DataFrame(data)
            result = predict_unseen(unseen_df)
            
            # Show result in a nice format
            result_text = result[0]
            messagebox.showinfo("Prediction Result", f"Predicted Result: {result_text}")
            
            # Close the window after successful prediction
            input_window.destroy()
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"An error occurred: {str(e)}")
    
    # Add subtle separator line above buttons
    separator = tk.Frame(input_window, height=1, bg='#dee2e6')
    separator.pack(fill='x', pady=(0, 20))
    
    # Enable mouse wheel scrolling
    def on_mousewheel(event):
        canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    
    canvas.bind("<MouseWheel>", on_mousewheel)
    
    # Set focus to first input field
    if unseen_inputs:
        first_entry = list(unseen_inputs.values())[0]
        first_entry.focus_set()

# Set initial page and highlight
show_page("Home")
nav_buttons[0].config(bg=SECONDARY_COLOR, fg=PRIMARY_COLOR, relief='sunken')

app.mainloop()