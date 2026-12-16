# Colab Blender 3D Viral Studio

Google Colab GPU (`T4` / `L4` / `A100`) par headless Blender Cycles (`OPTIX` / `CUDA` + `AgX` + `OpenImageDenoise`) se vertical 9:16 3D videos render karne, Sarvam AI / Edge-TTS voiceover generate karne, aur clean mobile captions + `-14 LUFS` audio ke saath MP4 export karne ka ready-to-run workflow.

## Files

| File | Kaam |
| --- | --- |
| [Blender_3D_Viral_Studio.ipynb](Blender_3D_Viral_Studio.ipynb) | Google Colab notebook (`Runtime -> Run all`) |
| [scripts/blender_render_pipeline.py](scripts/blender_render_pipeline.py) | Blender Cycles GPU/CPU renderer (custom `.blend`/`.glb`/`.fbx` ya built-in atmospheric demo) |
| [scripts/audio_and_captions.py](scripts/audio_and_captions.py) | Sarvam AI / Edge-TTS / custom voice, ASS+SRT captions, `-14 LUFS` mix aur FFmpeg mux |
| [sample_project/script.txt](sample_project/script.txt) | Example 4-line Hinglish script |
| [sample_project/project.json](sample_project/project.json) | Example project configuration |

## Google Colab mein kaise chalayein (1-Click Link + Run All)

1. Is link ko Google Colab mein kholein (GitHub se auto-sync hota hai — Drive par manually scripts upload karne ki zaroorat nahi):
   `https://colab.research.google.com/github/duxtami/ai-videos-colab-studio/blob/main/Blender_3D_Viral_Studio.ipynb`
2. Menu mein **Runtime -> Change runtime type -> T4 GPU** (ya better GPU) chunein.
3. *(Optional)* Expressive Hindi voice ke liye Colab ke left sidebar mein **Secrets (Key icon)** khol kar `SARVAM_API_KEY` add karein. Key na ho toh `TTS_MODE = "auto"` bina ruke free Edge-TTS (`hi-IN-MadhurNeural`) use karega.
4. **Runtime -> Run all** dabayein:
   - Pehli baar official Blender `4.3.2` Linux x64 (`~352 MB`) Google Drive ke `.cache/` mein download hoga (agli baar instant extract hoga).
   - Agar `MyDrive/AI_Videos_Colab/projects/<PROJECT_SLUG>/` mein aapne apni `.blend`, `script.txt`, `voice.*`, ya `music.*` files rakhi hain, toh wahi use hongi — warna built-in atmospheric dusk workshop demo scene render hoga.
   - Final MP4, `.srt` captions, contact sheet, aur `.qc.json` seedhe Google Drive ke `projects/<PROJECT_SLUG>/output/` mein save honge.

## Reference-Style (`@Sherrybaaz`) Character Videos ke liye Tip

- Built-in demo procedural props + Cycles volumetric lighting + shallow DOF dikhata hai.
- Jab aapko realistic 3D human characters aur ghar/shop sets chahiye hon, toh apna rigged `.blend` (ya Mixamo/CC0 `.glb`/`.fbx` characters) `MyDrive/AI_Videos_Colab/projects/<PROJECT_SLUG>/scene.blend` ke naam se daal dein — pipeline automatic us `.blend` ko khol kar Cycles GPU par render karega aur resumable PNG frames bachata jayega.
