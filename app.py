                        continue

        # Audio
        with t_audio:
            mins = st.slider("Approximate length (minutes)", 1, 8, 3, key="am")
            if st.button("Generate audio overview", key="ga", type="primary"):
                c = get_client()
                with st.spinner("Writing and recording..."):
                    script = ask_text(
                        "You write engaging spoken study summaries. Plain sentences only: no headings, "
                        "bullets or markdown.",
                        f"Write a clear spoken overview of about {mins * 150} words of this content:\n\n{src}")
                    out["audio"] = {"script": script, "bytes": tts(c, script, voice_n)}
            if out.get("audio"):
                st.audio(out["audio"]["bytes"], format="audio/mp3")
                st.download_button("⬇ Download MP3", out["audio"]["bytes"], "overview.mp3", "audio/mpeg")
                with st.expander("Script"):
                    st.write(out["audio"]["script"])

        # Video
        with t_video:
            nsl = st.slider("Number of slides", 4, 8, 6, key="nsl")
            prov = st.selectbox("Image model",
                                ["GPT Image (gpt-image-1)", "FLUX (via Replicate)", "None (text slides only)"],
                                key="prov")
            if st.button("Generate video summary", key="gv", type="primary"):
                c = get_client()
                if prov.startswith("FLUX") and not replicate_token:
                    st.warning("Add a Replicate token in the sidebar to use FLUX.")
                    st.stop()
                bar = st.progress(0.0, "Planning slides...")
                data = ask_json(
                    'You design short educational videos. Respond with JSON only: {"slides":[{"title":"...",'
                    '"bullets":["...","...","..."],"narration":"2-3 spoken sentences","image_prompt":"a '
                    'visual scene that illustrates the slide"}]}. Slides must cover the content in order.',
                    f"Create {nsl} slides summarizing this content:\n\n{src}")
                slides = data.get("slides", [])[:nsl]
                try:
                    out["video"] = build_video(c, slides, prov, bar)
                except Exception as e:
                    st.error(f"Video creation failed: {e}")
                bar.empty()
            if out.get("video"):
                st.video(out["video"])
                st.download_button("⬇ Download MP4", out["video"], "summary.mp4", "video/mp4")

# ---------------------------- YouTube podcast -------------------------------
with tab_yt:
    st.write("Paste a YouTube link and get a podcast where two AI hosts explain the whole video.")
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    minutes = st.slider("Podcast length (minutes)", 10, 15, 12)
    if st.button("🎙️ Create podcast", type="primary"):
        if not url.strip():
            st.warning("Please paste a YouTube link.")
        else:
            c = get_client()
            bar = st.progress(0.0, "Getting the video text...")
            try:
                transcript = youtube_text(c, url.strip())
                lines, audio, words = make_podcast(c, transcript, minutes, bar)
                st.session_state.out["podcast"] = {"lines": lines, "audio": audio, "words": words}
            except Exception as e:
                st.error(str(e))
            bar.empty()
    pod = st.session_state.out.get("podcast")
    if pod:
        st.success(f"Podcast ready: about {pod['words'] / 150:.0f} minutes of speech.")
        st.audio(pod["audio"], format="audio/mp3")
        st.download_button("⬇ Download podcast MP3", pod["audio"], "podcast.mp3", "audio/mpeg")
        with st.expander("Script"):
            for l in pod["lines"]:
                st.markdown(f"**{'Alex' if l['speaker'] == 'A' else 'Sam'}:** {l['text']}")

# ---------------------------- Exact edit ------------------------------------
with tab_edit:
    st.write("Describe exactly what to change. Only the parts you mention are edited; everything else stays identical.")
    eup = st.file_uploader(
        "File to edit (Word, PowerPoint or text-based files)",
        type=["docx", "pptx", "txt", "md", "csv", "json", "html", "py", "js", "css", "xml", "yaml", "yml",
              "tex", "srt"],
        key="edit_up",
    )
    instr = st.text_area("Instruction", placeholder='e.g. Replace "Acme Corp" with "Globex Inc" everywhere.')
    if st.button("Apply edit", type="primary"):
        if not eup or not instr.strip():
            st.warning("Please upload a file and write an instruction.")
        else:
            try:
                f = load_units(eup.name, eup.getvalue())
                changes = run_edit(f, instr.strip())
                st.session_state.edit_result = {
                    "bytes": save_file(f) if changes else eup.getvalue(),
                    "name": "edited_" + eup.name,
                    "changes": changes,
                }
            except UnicodeDecodeError:
                st.error("This text file is not UTF-8 encoded, so it can't be edited safely.")
            except Exception as e:
                st.error(f"Could not edit this file: {e}")
    res = st.session_state.edit_result
    if res:
        if not res["changes"]:
            st.info("No changes were needed. The file is unchanged.")
        else:
            st.success(f"{len(res['changes'])} part(s) changed. Everything else was left untouched.")
            st.dataframe(
                [{"Item #": i + 1, "Before": o, "After": n} for i, o, n in res["changes"]],
                use_container_width=True,
            )
        st.download_button("⬇ Download edited file", res["bytes"], res["name"])








