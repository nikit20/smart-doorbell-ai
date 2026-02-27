import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox

# Function to load CSV data automatically
def load_csv():
    try:
        # Read the CSV file
        df = pd.read_csv("data.csv")
        
        # Clear previous content in the treeview
        for row in tree.get_children():
            tree.delete(row)
        
        # Set up columns for the Treeview
        tree["columns"] = list(df.columns)
        tree["show"] = "headings"  # Hide the first empty column
        
        # Configure column headings with resizable columns
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=150, anchor="center", stretch=True)
        
        # Insert data rows
        for index, row in df.iterrows():
            tree.insert("", "end", values=list(row))
        
        # Update status
        status_label.config(text=f"Loaded {len(df)} rows from 'data.csv'")
    
    except FileNotFoundError:
        messagebox.showerror("Error", "File 'data.csv' not found!")
        status_label.config(text="Error: File not found")
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {str(e)}")
        status_label.config(text=f"Error: {str(e)}")

# Function to search through the table
def search_table(event=None):
    search_term = search_entry.get().lower()
    for row in tree.get_children():
        tree.delete(row)
    
    try:
        df = pd.read_csv("data.csv")
        filtered_df = df[df.apply(lambda row: search_term in str(row).lower(), axis=1)]
        
        for index, row in filtered_df.iterrows():
            tree.insert("", "end", values=list(row))
        
        status_label.config(text=f"Showing {len(filtered_df)} rows matching '{search_term}'")
    except Exception as e:
        status_label.config(text=f"Error during search: {str(e)}")

# Toggle full-screen mode (optional exit with ESC key)
def toggle_fullscreen(event=None):
    root.attributes("-fullscreen", not root.attributes("-fullscreen"))

# Create the main window
root = tk.Tk()
root.title("CSV Viewer")
root.attributes('-fullscreen', True)  # Start in full-screen mode
root.configure(bg="#eceff1")  # Light gray background

# Bind ESC key to exit full-screen (optional)
root.bind("<Escape>", toggle_fullscreen)

# Style configuration for a sleek, modern UI
style = ttk.Style()
style.theme_use("clam")
style.configure("Treeview", background="#ffffff", foreground="#212121", rowheight=28, font=("Segoe UI", 10))
style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"), background="#1976d2", foreground="white")
style.map("Treeview", background=[("selected", "#bbdefb")], foreground=[("selected", "#0d47a1")])
style.configure("TButton", font=("Segoe UI", 10), padding=5)
style.map("TButton", background=[("active", "#42a5f5")], foreground=[("active", "white")])

# Top frame for search and reload
top_frame = ttk.Frame(root, padding=10)
top_frame.pack(fill="x")

# Search bar
search_label = ttk.Label(top_frame, text="Search:", font=("Segoe UI", 10))
search_label.pack(side="left", padx=5)
search_entry = ttk.Entry(top_frame, width=40, font=("Segoe UI", 10))
search_entry.pack(side="left", padx=5)
search_entry.bind("<KeyRelease>", search_table)  # Search as you type

# Reload button
reload_button = ttk.Button(top_frame, text="Reload", command=load_csv)
reload_button.pack(side="right", padx=5)

# Main frame for the Treeview
main_frame = ttk.Frame(root, padding=10)
main_frame.pack(fill="both", expand=True)

# Scrollbars for the Treeview
vsb = ttk.Scrollbar(main_frame, orient="vertical")
vsb.pack(side="right", fill="y")
hsb = ttk.Scrollbar(main_frame, orient="horizontal")
hsb.pack(side="bottom", fill="x")

# Create the Treeview widget
tree = ttk.Treeview(main_frame, yscrollcommand=vsb.set, xscrollcommand=hsb.set)
tree.pack(fill="both", expand=True)  # Expand fully in both directions
vsb.config(command=tree.yview)
hsb.config(command=tree.xview)

# Status bar at the bottom
status_label = tk.Label(root, text="No file loaded", bg="#eceff1", font=("Segoe UI", 10), fg="#424242")
status_label.pack(side="bottom", pady=5, fill="x")

# Automatically load the CSV when the program starts
load_csv()

# Run the application
root.mainloop()