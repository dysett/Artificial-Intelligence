from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import joblib
from PIL import Image, ImageOps, ImageTk

from predict_photo import LAB_DIR, compare_predictions

EXAMPLE = LAB_DIR / "examples" / "RAISIN_GRADE1_121.jpg"
BACKGROUND = "#eef4f1"
CARD = "#ffffff"
INK = "#172e26"
MUTED = "#456056"
ACCENT = "#176752"


class RaisinApp:
    def __init__(self, root, model_bundle):
        self.root = root
        self.model_bundle = model_bundle
        self.preview_image = None
        root.title("Класифікація родзинок")
        root.geometry("938x502")
        root.minsize(866, 480)
        root.configure(bg=BACKGROUND)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Raisin.Treeview", font=("Segoe UI", 11), rowheight=43,
                        background=CARD, fieldbackground=CARD, foreground=INK, borderwidth=0)
        style.configure("Raisin.Treeview.Heading", font=("Segoe UI", 10, "bold"),
                        background="#e0eee8", foreground=INK, relief="flat", padding=(6, 7))

        page = tk.Frame(root, bg=BACKGROUND, padx=24, pady=20)
        page.pack(fill="both", expand=True)
        page.grid_columnconfigure(1, weight=1)
        page.grid_rowconfigure(2, weight=1)
        tk.Label(page, text="Класифікація родзинок", font=("Segoe UI", 26, "bold"),
                 fg=INK, bg=BACKGROUND, anchor="w").grid(row=0, columnspan=2, sticky="ew")

        actions = tk.Frame(page, bg=BACKGROUND)
        actions.grid(row=1, columnspan=2, sticky="w", pady=(12, 18))
        tk.Button(actions, text="Відкрити фото", command=self.choose_photo, font=("Segoe UI", 12, "bold"),
                  bg=ACCENT, fg=CARD, activebackground="#10503f", activeforeground=CARD,
                  relief="flat", padx=16, pady=6, cursor="hand2").pack(side="left")
        tk.Button(actions, text="Тестове фото", command=self.show_example, font=("Segoe UI", 11),
                  bg=CARD, fg=INK, activebackground="#e0eee8", relief="flat",
                  padx=14, pady=6, cursor="hand2").pack(side="left", padx=(10, 0))

        photo_panel = tk.Frame(page, bg=CARD, padx=12, pady=12)
        photo_panel.grid(row=2, column=0, sticky="new", padx=(0, 15))
        self.preview = tk.Label(photo_panel, bg=CARD)
        self.preview.pack()
        self.caption = tk.Label(photo_panel, bg=CARD, fg=MUTED, justify="center",
                                font=("Segoe UI", 10), wraplength=225)
        self.caption.pack(fill="x", pady=(8, 0))

        result_panel = tk.Frame(page, bg=CARD, padx=14, pady=13)
        result_panel.grid(row=2, column=1, sticky="new")
        tk.Label(result_panel, text="Прогнози моделей", anchor="w", bg=CARD, fg=INK,
                 font=("Segoe UI", 15, "bold")).pack(fill="x", pady=(0, 11))
        columns = ("Модель", "Прогноз", "Оцінка", "Black", "Grade 1", "Premium")
        self.table = ttk.Treeview(result_panel, columns=columns, show="headings", height=3,
                                  selectmode="none", style="Raisin.Treeview")
        for heading, width in zip(columns, (166, 70, 72, 58, 65, 68)):
            self.table.heading(heading, text=heading)
            self.table.column(heading, width=width, minwidth=width,
                              anchor="w" if heading == "Модель" else "center",
                              stretch=heading == "Модель")
        self.table.tag_configure("alternate", background="#f1f7f4")
        self.table.pack(fill="x")
        tk.Label(result_panel, text="Відсотки показують оцінки категорій для вибраного фото.",
                 bg=CARD, fg=MUTED, anchor="w", font=("Segoe UI", 10)).pack(fill="x", pady=(11, 0))

    def choose_photo(self):
        filename = filedialog.askopenfilename(
            parent=self.root, title="Вибрати фото родзинки",
            filetypes=(("Зображення JPG або PNG", "*.jpg *.jpeg *.png"), ("Усі файли", "*.*")),
        )
        if filename:
            try:
                self.show_photo(Path(filename))
            except (OSError, ValueError) as error:
                messagebox.showerror("Помилка читання фото", str(error), parent=self.root)

    def show_example(self):
        self.show_photo(EXAMPLE, actual="Grade 1")

    def show_photo(self, path, actual=None):
        results = compare_predictions(path, self.model_bundle)
        with Image.open(path) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
            photo.thumbnail((225, 225), Image.Resampling.LANCZOS)
            preview = ImageTk.PhotoImage(photo, master=self.root)

        self.preview_image = preview
        self.preview.configure(image=preview)
        caption = f"{path.name}\nФактична категорія — {actual}" if actual else path.name
        self.caption.configure(text=caption)
        for row in self.table.get_children():
            self.table.delete(row)
        for index, (name, scores) in enumerate(results.iterrows()):
            self.table.insert("", "end", values=(name, *scores.tolist()),
                              tags=("alternate",) if index % 2 else ())


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        models = joblib.load(LAB_DIR / "photo_models.joblib")
        app = RaisinApp(root, models)
        app.show_example()
    except (OSError, ValueError, ImportError) as error:
        messagebox.showerror("Класифікація родзинок", f"Не вдалося запустити застосунок.\n{error}", parent=root)
        root.destroy()
        raise SystemExit(1) from error
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
