import tkinter as tk
from tkinter import filedialog
from main import analyze_video

root = tk.Tk()

root.title("Motion Trace")
root.geometry("900x600")

selected_video_path = ""
def select_video():
    global selected_video_path

    video_path=filedialog.askopenfilename(
    filetypes=[("Video files", "*.mp4 *.avi *.mov")]
    )
    if video_path:
        video_label.config(text=f"Selected video: {video_path}")
        selected_video_path = video_path

def start_analysis():
    if(selected_video_path):
        analyze_video(selected_video_path)
    else:
        video_label.config(text="Please select a video first")





video_label=tk.Label(root,text="No video selected")
video_label.pack()


select_button= tk.Button(root,text="Select Video",command = select_video)
select_button.pack()
analyze_button= tk.Button(root,text="Analyze Video",command = start_analysis)
analyze_button.pack()

root.mainloop()