"""Hold complete frames on a 24 fps timeline. Remux the original AAC packets."""
import sys
from fractions import Fraction


def position(index, hold):
    return index - index % hold


def export(source, output, hold):
    import av

    if hold not in (2, 3, 4):
        raise ValueError("Invalid exposure")
    with av.open(source) as src, av.open(output, "w", options={"movflags": "+faststart"}) as dst:
        video = src.streams.video[0]
        if video.average_rate != 24:
            raise ValueError("Expected 24 fps H3 footage")
        stream = dst.add_stream("libx264", rate=24)
        stream.width, stream.height = video.width, video.height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "15", "preset": "fast"}
        audio = dst.add_stream_from_template(src.streams.audio[0]) if src.streams.audio else None
        index = 0
        for packet in src.demux():  # pyright: ignore[reportAttributeAccessIssue]
            if packet.stream.type == "audio" and audio and packet.dts is not None:
                packet.stream = audio
                dst.mux(packet)
            elif packet.stream.type == "video":
                for frame in packet.decode():
                    if index == position(index, hold):
                        key = frame.to_ndarray(format="yuv420p")  # pyright: ignore[reportAttributeAccessIssue, reportCallIssue]
                    current = av.VideoFrame.from_ndarray(key, format="yuv420p")
                    current.pts, current.time_base = index, Fraction(1, 24)
                    for encoded in stream.encode(current):
                        dst.mux(encoded)
                    index += 1
        for encoded in stream.encode():
            dst.mux(encoded)
        if index != video.frames or not index:
            raise RuntimeError("Incomplete source video")


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], int(sys.argv[3]))
