import re

file_path = "/Users/qv/.gemini/antigravity/brain/f65ac4cc-29e3-4e5f-8d86-6f2b5276e907/walkthrough.md"
with open(file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    # Need to skip Part 1 because I already manually shifted 5,6,7,8.
    # Wait, in Part 1, I already changed Slide 7 -> Slide 8.
    # So right now, there are TWO "Slide 8"s in the document.
    # One is "Slide 8 [資料前處理]"
    # The other is "Slide 8 [章節過場頁 2]"
    # I should start incrementing only after reaching "Part 2"
    pass

