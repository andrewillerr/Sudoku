# Generating Sudoku Puzzles via Linear Programming and Backtracking for AI Dataset
# KASETSART UNIVERSITY SAKONNAKHON PROVINCE CAMPUS (Refactored Version)

import pulp
import random
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import sys

sys.setrecursionlimit(20000)

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
DIFFICULTY_RANGES = {
    "ง่ายมาก (Very Easy)": (47, 80),
    "ง่าย (Easy)": (36, 46),
    "ปานกลาง (Medium)": (32, 35),
    "ยาก (Hard)": (28, 31),
    "ยากมาก (Very Hard)": (17, 27)
}

# ==============================================================================
# ILP GENERATOR (Phase 1)
# ==============================================================================
class SudokuILPGenerator:
    def __init__(self, size=9):
        self.size = size
        self.sub_size = int(size**0.5)

    def generate_full_grid(self):
        prob = pulp.LpProblem("Sudoku_Full_Grid", pulp.LpMinimize)
        rows = range(self.size)
        cols = range(self.size)
        vals = range(1, self.size + 1)
        x = pulp.LpVariable.dicts("x", (rows, cols, vals), cat=pulp.LpBinary)

        # Constraints
        for r in rows:
            for c in cols:
                prob += pulp.lpSum(x[r][c][v] for v in vals) == 1
        for r in rows:
            for v in vals:
                prob += pulp.lpSum(x[r][c][v] for c in cols) == 1
        for c in cols:
            for v in vals:
                prob += pulp.lpSum(x[r][c][v] for r in rows) == 1
        for r_box in range(0, self.size, self.sub_size):
            for c_box in range(0, self.size, self.sub_size):
                for v in vals:
                    prob += pulp.lpSum(
                        x[r_box + i][c_box + j][v]
                        for i in range(self.sub_size)
                        for j in range(self.sub_size)
                    ) == 1

        # Random Seeds
        seeds = {}
        attempts = 0
        while len(seeds) < 5 and attempts < 100:
            attempts += 1
            r, c, v = random.randrange(self.size), random.randrange(self.size), random.randrange(1, self.size + 1)
            if (r, c) in seeds: continue
            
            valid = True
            for (rr, cc), vv in seeds.items():
                if rr == r and vv == v: valid = False
                if cc == c and vv == v: valid = False
                if (rr // self.sub_size == r // self.sub_size) and (cc // self.sub_size == c // self.sub_size) and vv == v: valid = False
            
            if valid:
                seeds[(r, c)] = v
                prob += x[r][c][v] == 1

        prob += 0 # Objective
        prob.solve(pulp.PULP_CBC_CMD(msg=False))

        grid = np.zeros((self.size, self.size), dtype=int)
        if pulp.LpStatus[prob.status] == "Optimal":
            for r in rows:
                for c in cols:
                    for v in vals:
                        if pulp.value(x[r][c][v]) > 0.5:
                            grid[r][c] = v
                            break
            return grid
        return None

# ==============================================================================
# BACKTRACKING CHECKER (Phase 2 & 3)
# ==============================================================================
class BacktrackingSolver:
    def __init__(self, size=9):
        self.size = size
        self.sub_size = int(size**0.5)

    def count_solutions(self, grid, limit=2):
        self.solutions = 0
        self._solve(grid, limit)
        return self.solutions

    def _solve(self, grid, limit):
        if self.solutions >= limit: return
        empty = self.find_empty(grid)
        if not empty:
            self.solutions += 1
            return
        
        r, c = empty
        for num in range(1, self.size + 1):
            if self.is_valid(grid, r, c, num):
                grid[r][c] = num
                self._solve(grid, limit)
                grid[r][c] = 0

    def find_empty(self, grid):
        for r in range(self.size):
            for c in range(self.size):
                if grid[r][c] == 0: return (r, c)
        return None

    def is_valid(self, grid, r, c, num):
        if num in grid[r, :] or num in grid[:, c]: return False
        sr, sc = self.sub_size * (r // self.sub_size), self.sub_size * (c // self.sub_size)
        if num in grid[sr:sr+self.sub_size, sc:sc+self.sub_size]: return False
        return True

# ==============================================================================
# GUI APPLICATION
# ==============================================================================
class SudokuDatasetApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku AI Dataset Generator")
        self.root.geometry("600x550")
        self.root.configure(padx=20, pady=20)
        
        self.is_running = False
        self.stop_event = threading.Event()
        self.dataset = []
        
        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="Sudoku Dataset Generator", font=("Arial", 16, "bold")).pack(pady=(0, 15))

        # --- Inputs ---
        frm_input = tk.Frame(self.root)
        frm_input.pack(fill=tk.X, pady=5)

        tk.Label(frm_input, text="ขนาดตาราง (Grid Size):", width=20, anchor="w").grid(row=0, column=0, pady=5)
        self.ent_size = tk.Entry(frm_input, width=10)
        self.ent_size.insert(0, "9")
        self.ent_size.grid(row=0, column=1, sticky="w")
        tk.Label(frm_input, text="* ปัจจุบันรองรับระดับความยากเฉพาะ 9x9", fg="gray", font=("Arial", 8)).grid(row=0, column=2, padx=10)

        tk.Label(frm_input, text="ระดับความยาก (Difficulty):", width=20, anchor="w").grid(row=1, column=0, pady=5)
        self.combo_diff = ttk.Combobox(frm_input, values=list(DIFFICULTY_RANGES.keys()), state="readonly", width=25)
        self.combo_diff.set("ปานกลาง (Medium)")
        self.combo_diff.grid(row=1, column=1, columnspan=2, sticky="w")

        tk.Label(frm_input, text="จำนวนที่ต้องการ (Amount):", width=20, anchor="w").grid(row=2, column=0, pady=5)
        self.ent_amount = tk.Entry(frm_input, width=10)
        self.ent_amount.insert(0, "100")
        self.ent_amount.grid(row=2, column=1, sticky="w")

        # --- Controls ---
        frm_btn = tk.Frame(self.root)
        frm_btn.pack(fill=tk.X, pady=15)
        
        self.btn_start = tk.Button(frm_btn, text="▶ เริ่มสร้าง Dataset", bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), command=self.start_generation)
        self.btn_start.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)
        
        self.btn_stop = tk.Button(frm_btn, text="⛔ หยุด", bg="#F44336", fg="white", font=("Arial", 10, "bold"), state="disabled", command=self.stop_generation)
        self.btn_stop.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)

        # --- Progress ---
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(self.root, variable=self.progress_var, maximum=100)
        self.progress.pack(fill=tk.X, pady=5)

        self.lbl_status = tk.Label(self.root, text="สถานะ: พร้อมทำงาน", fg="blue")
        self.lbl_status.pack(pady=5)

        # --- Log ---
        self.txt_log = tk.Text(self.root, height=12, bg="#1E1E1E", fg="#00FF00", font=("Consolas", 9))
        self.txt_log.pack(fill=tk.BOTH, expand=True, pady=5)

    def log(self, message):
        self.root.after(0, lambda: self._write_log(message))
        
    def _write_log(self, message):
        self.txt_log.insert(tk.END, message + "\n")
        self.txt_log.see(tk.END)

    def grid_to_string(self, grid):
        return "".join(str(int(val)) for val in grid.flatten())

    def start_generation(self):
        if self.is_running: return
        
        try:
            self.target_amount = int(self.ent_amount.get())
            if self.target_amount <= 0: raise ValueError
            size = int(self.ent_size.get())
            if size != 9:
                messagebox.showwarning("Warning", "ระบบคำใบ้ออกแบบมาสำหรับ 9x9 เท่านั้น ระบบจะรันที่ 9x9")
                size = 9
        except:
            messagebox.showerror("Error", "กรุณากรอกจำนวนตัวเลขที่ถูกต้อง")
            return

        self.difficulty_key = self.combo_diff.get()
        self.min_clues, self.max_clues = DIFFICULTY_RANGES[self.difficulty_key]
        
        self.dataset = []
        self.is_running = True
        self.stop_event.clear()
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.txt_log.delete(1.0, tk.END)
        self.progress_var.set(0)
        
        self.log(f"เริ่มสร้าง Dataset จำนวน {self.target_amount} ตาราง")
        self.log(f"ระดับ: {self.difficulty_key} (คำใบ้ {self.min_clues}-{self.max_clues} ตัว)")
        self.log("-" * 50)
        
        threading.Thread(target=self.generation_thread, daemon=True).start()

    def generation_thread(self):
        ilp_gen = SudokuILPGenerator(size=9)
        checker = BacktrackingSolver(size=9)
        
        generated_count = 0
        attempts = 0
        
        while generated_count < self.target_amount and not self.stop_event.is_set():
            attempts += 1
            
            # 1. Generate Full Grid
            full_grid = ilp_gen.generate_full_grid()
            if full_grid is None: continue
            
            # 2. Punch Holes (Start from min_clues)
            puzzle = full_grid.copy()
            cells = [(r, c) for r in range(9) for c in range(9)]
            random.shuffle(cells)
            
            cells_to_remove = 81 - self.min_clues
            for r, c in cells[:cells_to_remove]:
                puzzle[r][c] = 0
                
            removed_cells = cells[:cells_to_remove]
            random.shuffle(removed_cells) # สุ่มเตรียมไว้สำหรับเติมคำใบ้กลับ
            
            # 3. Auto-Clue Fix Logic
            is_unique = False
            current_clues = self.min_clues
            
            while True:
                puzzle_copy = puzzle.copy()
                sols = checker.count_solutions(puzzle_copy, limit=2)
                
                if sols == 1:
                    is_unique = True
                    break
                    
                # ไม่ Unique -> เติมคำใบ้ 1 ช่อง
                if current_clues >= self.max_clues or not removed_cells:
                    break # ทะลุเพดาน Max Clue แล้ว ทิ้งตารางนี้
                
                r, c = removed_cells.pop()
                puzzle[r][c] = full_grid[r][c]
                current_clues += 1
            
            # 4. Save to Dataset if valid
            if is_unique:
                generated_count += 1
                puzzle_str = self.grid_to_string(puzzle)
                solution_str = self.grid_to_string(full_grid)
                
                self.dataset.append({
                    "Puzzle": puzzle_str,
                    "Solution": solution_str,
                    "Difficulty": self.difficulty_key.split(" ")[0],
                    "Clues": current_clues
                })
                
                self.log(f"[{generated_count}/{self.target_amount}] สำเร็จ! คำใบ้: {current_clues} ตัว (พยายามทั้งหมด {attempts} รอบ)")
                self.root.after(0, lambda c=generated_count: self.progress_var.set((c / self.target_amount) * 100))
                attempts = 0 # Reset attempts counter for the next grid

        self.root.after(0, self.finish_generation)

    def stop_generation(self):
        self.stop_event.set()
        self.log("\n[!] ผู้ใช้สั่งหยุดการทำงาน...")

    def finish_generation(self):
        self.is_running = False
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        
        if self.dataset:
            self.export_csv()
            self.lbl_status.config(text="สร้าง Dataset เสร็จสมบูรณ์ และบันทึกเป็น CSV แล้ว", fg="green")
        else:
            self.lbl_status.config(text="ยกเลิกการสร้าง (ไม่มีข้อมูล)", fg="red")

    def export_csv(self):
        df = pd.DataFrame(self.dataset)
        filename = f"Sudoku_Dataset_{int(time.time())}.csv"
        df.to_csv(filename, index=False)
        self.log("-" * 50)
        self.log(f"บันทึกไฟล์สำเร็จ: {filename}")
        self.log(f"ตัวอย่าง Puzzle: {self.dataset[0]['Puzzle'][:15]}...")
        messagebox.showinfo("Export Success", f"บันทึกข้อมูล {len(self.dataset)} แถว ลงไฟล์\n{filename}\nเรียบร้อยแล้ว!")

if __name__ == "__main__":
    root = tk.Tk()
    app = SudokuDatasetApp(root)
    root.mainloop()