import streamlit as st
from faster_whisper import WhisperModel
import tempfile
import os
from docx import Document
import json
from datetime import datetime
import io

# Configure Streamlit page
st.set_page_config(
    page_title="Whisper Transcription (CPU Mode)",
    page_icon="🎙",
    layout="wide"
)

@st.cache_resource
def load_faster_whisper_model(model_size):
    """Load Faster-Whisper model for CPU"""
    return WhisperModel(
        model_size,
        device="cpu",  # Force CPU
        compute_type="int8"  # Optimized for CPU
    )

def create_docx_file(transcription_text, filename):
    """Create a DOCX file with the transcription"""
    doc = Document()
    doc.add_heading("Audio Transcription", 0)
    doc.add_paragraph(f"Transcribed on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph(f"Original file: {filename}")
    doc.add_heading("Transcribed Text", level=1)
    doc.add_paragraph(transcription_text)

    docx_buffer = io.BytesIO()
    doc.save(docx_buffer)
    docx_buffer.seek(0)
    return docx_buffer.getvalue()

def create_json_file(result):
    """Create a JSON file with full transcription result"""
    return json.dumps(result, ensure_ascii=False, indent=4)

def main():
    st.image("logo.png", width=150)
    st.title("🎙 Whisper Audio Transcription (CPU Mode)")
    st.markdown("Upload your audio or video file and get accurate transcription using Faster-Whisper (CPU-Only)")

    st.sidebar.header("⚙ Settings")
    model_size = st.sidebar.selectbox(
        "Select Model",
        ["tiny", "base", "small", "medium", "large-v2"],
        index=1,
        help="Larger models are more accurate but slower. 'base' is a good balance."
    )

    model_info = {
        "tiny": "🚀 Fastest, least accurate (~39 MB)",
        "base": "⚡ Good balance of speed/accuracy (~74 MB)",
        "small": "📊 Better accuracy, slower (~244 MB)",
        "medium": "🎯 High accuracy, slower (~769 MB)",
        "large-v2": "🏆 Best accuracy, slowest (~1550 MB)"
    }
    st.sidebar.info(model_info[model_size])

    uploaded_file = st.file_uploader(
        "Choose an audio or video file",
        type=['mp3', 'wav', 'm4a', 'flac', 'ogg', 'mp4', 'avi', 'mov', 'mkv'],
        help="Supported formats: MP3, WAV, M4A, FLAC, OGG, MP4, AVI, MOV, MKV"
    )

    if uploaded_file is not None:
        file_details = {
            "Filename": uploaded_file.name,
            "File Size": f"{uploaded_file.size / (1024*1024):.2f} MB",
            "File Type": uploaded_file.type
        }

        with st.expander("📁 File Details", expanded=False):
            for key, value in file_details.items():
                st.write(f"{key}:** {value}")

        if st.button("🚀 Start Transcription", type="primary"):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name

                with st.spinner(f"Loading model ({model_size}) on CPU..."):
                    model = load_faster_whisper_model(model_size)

                with st.spinner("🎯 Transcribing audio... Please wait."):
                    segments, info = model.transcribe(tmp_file_path, beam_size=5)

                    transcription_text = ""
                    segment_list = []
                    for segment in segments:
                        text = segment.text.strip()
                        transcription_text += text + " "
                        segment_list.append({
                            "start": segment.start,
                            "end": segment.end,
                            "text": text
                        })

                    result = {
                        "language": info.language,
                        "segments": segment_list,
                        "text": transcription_text.strip()
                    }

                os.unlink(tmp_file_path)

                if transcription_text.strip():
                    st.success("🎉 Transcription completed successfully!")
                    st.balloons()

                    st.markdown("### 📝 Transcribed Text")
                    st.text_area(
                        "Transcription Result",
                        value=transcription_text.strip(),
                        height=300
                    )

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Detected Language", result['language'].upper())

                    st.markdown("### 📥 Download Options")
                    base_filename = os.path.splitext(uploaded_file.name)[0]
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        txt_content = f"Transcription of: {uploaded_file.name}\n"
                        txt_content += f"Transcribed on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                        txt_content += f"Model used: {model_size}\n"
                        txt_content += "-" * 50 + "\n\n"
                        txt_content += transcription_text

                        st.download_button(
                            label="📄 Download as TXT",
                            data=txt_content,
                            file_name=f"{base_filename}transcription{timestamp}.txt",
                            mime="text/plain"
                        )

                    with col2:
                        docx_content = create_docx_file(transcription_text, uploaded_file.name)
                        st.download_button(
                            label="📄 Download as DOCX",
                            data=docx_content,
                            file_name=f"{base_filename}transcription{timestamp}.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                        )

                    with col3:
                        json_content = create_json_file(result)
                        st.download_button(
                            label="📄 Download as JSON",
                            data=json_content,
                            file_name=f"{base_filename}transcription{timestamp}.json",
                            mime="application/json"
                        )

                    with st.expander("ℹ Transcription Details", expanded=False):
                        st.write(f"*Model used:* {model_size}")
                        st.write(f"*Detected language:* {result.get('language', 'Unknown')}")
                        st.write(f"*Number of segments:* {len(result['segments'])}")
                        if st.checkbox("Show detailed segments"):
                            for i, segment in enumerate(result['segments'][:10]):
                                start = f"{int(segment['start']//60):02d}:{int(segment['start']%60):02d}"
                                end = f"{int(segment['end']//60):02d}:{int(segment['end']%60):02d}"
                                st.write(f"[{start} - {end}]** {segment['text']}")
                            if len(result['segments']) > 10:
                                st.write(f"... and {len(result['segments']) - 10} more segments")

                else:
                    st.warning("⚠ No speech detected in the audio file.")

            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")
                st.info("💡 Troubleshooting tips:")
                st.write("- Ensure the file is valid and has clear speech")
                st.write("- Try a smaller file or different format")
                st.write("- Restart the app if the issue persists")

    else:
        st.info("👆 Please upload an audio or video file to start transcription.")

if __name__ == "__main__":

    main()
