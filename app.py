from __future__ import annotations

import heapq
import math
import random
import statistics
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import streamlit as st


# ==========================================
# DOMAIN MODEL
# ==========================================
Node = str
WeightedEdge = Tuple[Node, int]
AdjacencyMap = Dict[Node, List[WeightedEdge]]


@dataclass(frozen=True)
class RouteResult:
    distance: float
    path: List[Node]
    visited_count: int

    @property
    def found(self) -> bool:
        return math.isfinite(self.distance) and bool(self.path)


class Graph:
    def __init__(self) -> None:
        self.adj: AdjacencyMap = {}

    def add_node(self, node: Node) -> None:
        self.adj.setdefault(node, [])

    def add_edge(self, u: Node, v: Node, weight: int, bidirectional: bool = True) -> None:
        if weight < 0:
            raise ValueError("Dijkstra requires non-negative weights.")

        self.add_node(u)
        self.add_node(v)
        self._upsert_edge(u, v, weight)
        if bidirectional:
            self._upsert_edge(v, u, weight)

    def _upsert_edge(self, u: Node, v: Node, weight: int) -> None:
        neighbors = self.adj.setdefault(u, [])
        for idx, (neighbor, old_weight) in enumerate(neighbors):
            if neighbor == v:
                if weight < old_weight:
                    neighbors[idx] = (v, weight)
                return
        neighbors.append((v, weight))

    def neighbors(self, node: Node) -> List[WeightedEdge]:
        return self.adj.get(node, [])

    def nodes(self) -> List[Node]:
        return list(self.adj.keys())

    def has_node(self, node: Node) -> bool:
        return node in self.adj

    def edge_count(self) -> int:
        return sum(len(neighbors) for neighbors in self.adj.values()) // 2


# ==========================================
# SHORTEST PATH IMPLEMENTATIONS
# ==========================================

def reconstruct_path(previous: Dict[Node, Node], start: Node, target: Node) -> List[Node]:
    if start == target:
        return [start]
    if target not in previous:
        return []

    path = [target]
    current = target
    while current != start:
        current = previous[current]
        path.append(current)
    path.reverse()
    return path



def _validate_query(graph: Graph, start: Node, target: Node) -> str | None:
    if not graph.nodes():
        return "Graph rỗng."
    if not graph.has_node(start):
        return f"Node bắt đầu '{start}' không tồn tại."
    if not graph.has_node(target):
        return f"Node đích '{target}' không tồn tại."
    return None



def dijkstra_list_based(graph: Graph, start: Node, target: Node) -> RouteResult:
    error = _validate_query(graph, start, target)
    if error:
        raise ValueError(error)

    dist: Dict[Node, float] = {start: 0.0}
    previous: Dict[Node, Node] = {}
    visited: set[Node] = set()
    queue: List[Node] = [start]

    while queue:
        queue.sort(key=lambda node: dist.get(node, math.inf))
        current = queue.pop(0)

        if current in visited:
            continue
        visited.add(current)

        if current == target:
            break

        for neighbor, weight in graph.neighbors(current):
            if neighbor in visited:
                continue
            new_cost = dist[current] + weight
            if new_cost < dist.get(neighbor, math.inf):
                dist[neighbor] = new_cost
                previous[neighbor] = current
                if neighbor not in queue:
                    queue.append(neighbor)

    final_distance = dist.get(target, math.inf)
    path = reconstruct_path(previous, start, target) if math.isfinite(final_distance) else []
    return RouteResult(distance=final_distance, path=path, visited_count=len(visited))



def dijkstra_heap_based(graph: Graph, start: Node, target: Node) -> RouteResult:
    error = _validate_query(graph, start, target)
    if error:
        raise ValueError(error)

    dist: Dict[Node, float] = {start: 0.0}
    previous: Dict[Node, Node] = {}
    visited: set[Node] = set()
    priority_queue: List[Tuple[float, Node]] = [(0.0, start)]

    while priority_queue:
        current_dist, current = heapq.heappop(priority_queue)

        if current in visited:
            continue
        visited.add(current)

        if current == target:
            break

        for neighbor, weight in graph.neighbors(current):
            if neighbor in visited:
                continue
            new_cost = current_dist + weight
            if new_cost < dist.get(neighbor, math.inf):
                dist[neighbor] = new_cost
                previous[neighbor] = current
                heapq.heappush(priority_queue, (new_cost, neighbor))

    final_distance = dist.get(target, math.inf)
    path = reconstruct_path(previous, start, target) if math.isfinite(final_distance) else []
    return RouteResult(distance=final_distance, path=path, visited_count=len(visited))


# ==========================================
# FIXED CAMPUS DEMO GRAPH
# ==========================================
CAMPUS_POSITIONS: Dict[Node, Tuple[float, float]] = {
    "Library": (1.0, 4.2),
    "Cafeteria": (4.2, 4.2),
    "Dorm": (1.0, 2.0),
    "Lecture Hall": (3.0, 2.0),
    "Lab": (5.2, 2.0),
    "Bus Stop": (3.0, 0.4),
}

CAMPUS_EDGES: List[Tuple[Node, Node, int]] = [
    ("Library", "Dorm", 4),
    ("Library", "Cafeteria", 7),
    ("Dorm", "Lecture Hall", 3),
    ("Lecture Hall", "Cafeteria", 2),
    ("Lecture Hall", "Lab", 4),
    ("Lecture Hall", "Bus Stop", 5),
    ("Cafeteria", "Lab", 3),
    ("Dorm", "Bus Stop", 8),
    ("Lab", "Bus Stop", 3),
]


@st.cache_resource

def build_campus_graph() -> Graph:
    graph = Graph()
    for u, v, weight in CAMPUS_EDGES:
        graph.add_edge(u, v, weight)
    return graph


# ==========================================
# BENCHMARK HELPERS
# ==========================================
@st.cache_data(show_spinner=False)
def generate_random_graph(node_count: int, edge_count: int, seed: int) -> Graph:
    rng = random.Random(seed)
    graph = Graph()

    for idx in range(node_count):
        graph.add_node(str(idx))

    # Guarantee a backbone path so benchmark always has a valid route.
    for idx in range(node_count - 1):
        graph.add_edge(str(idx), str(idx + 1), rng.randint(1, 20))

    extra_edges = max(edge_count - (node_count - 1), 0)
    for _ in range(extra_edges):
        u = str(rng.randint(0, node_count - 1))
        v = str(rng.randint(0, node_count - 1))
        if u == v:
            continue
        graph.add_edge(u, v, rng.randint(1, 100))

    return graph



def benchmark_algorithm(
    algorithm,
    graph: Graph,
    start: Node,
    target: Node,
    runs: int = 7,
    warmups: int = 1,
) -> Dict[str, float]:
    samples: List[float] = []
    last_result: RouteResult | None = None

    total_runs = warmups + runs
    for index in range(total_runs):
        t0 = time.perf_counter()
        result = algorithm(graph, start, target)
        elapsed = time.perf_counter() - t0
        last_result = result
        if index >= warmups:
            samples.append(elapsed)

    assert last_result is not None
    return {
        "best": min(samples),
        "median": statistics.median(samples),
        "worst": max(samples),
        "distance": float(last_result.distance),
        "visited": float(last_result.visited_count),
    }


# ==========================================
# TEST SUITE
# ==========================================

def _build_test_graph() -> Graph:
    graph = Graph()
    graph.add_edge("A", "B", 1)
    graph.add_edge("B", "C", 2)
    graph.add_edge("A", "C", 5)
    graph.add_edge("C", "D", 1)
    graph.add_node("Z")
    return graph



def run_self_checks() -> List[Dict[str, str]]:
    graph = _build_test_graph()
    results: List[Dict[str, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append(
            {
                "Test": name,
                "Status": "PASS" if ok else "FAIL",
                "Chi tiết": detail,
            }
        )

    # Normal case
    result = dijkstra_heap_based(graph, "A", "D")
    record(
        "Normal case: tìm đường ngắn nhất",
        result.distance == 4 and result.path == ["A", "B", "C", "D"],
        f"distance={result.distance}, path={result.path}",
    )

    # Start equals target
    same_node = dijkstra_heap_based(graph, "A", "A")
    record(
        "Edge case: start == target",
        same_node.distance == 0 and same_node.path == ["A"],
        f"distance={same_node.distance}, path={same_node.path}",
    )

    # No path
    no_path = dijkstra_heap_based(graph, "A", "Z")
    record(
        "Edge case: không có đường đi",
        math.isinf(no_path.distance) and no_path.path == [],
        f"distance={no_path.distance}, path={no_path.path}",
    )

    # Invalid input
    try:
        dijkstra_heap_based(graph, "UNKNOWN", "A")
        record("Invalid input: node không tồn tại", False, "Expected ValueError")
    except ValueError as exc:
        record("Invalid input: node không tồn tại", True, str(exc))

    # Regression check
    old_result = dijkstra_list_based(graph, "A", "D")
    new_result = dijkstra_heap_based(graph, "A", "D")
    record(
        "Regression: bản mới vẫn đúng như bản cũ",
        old_result.distance == new_result.distance and old_result.path == new_result.path,
        f"old={old_result.path}/{old_result.distance}, new={new_result.path}/{new_result.distance}",
    )

    return results


# ==========================================
# PRESENTATION CONTENT
# ==========================================
PROMPT_CONTEXT = """Bạn là một senior software engineer và được yêu cầu xây dựng một web app giúp người dùng tìm đường đi giữa các tòa nhà trong khuôn viên trường đại học bằng thuật toán Dijkstra.

Bài toán được đặt ra là:
- Người dùng chọn điểm bắt đầu và điểm đích trong campus
- Hệ thống trả về đường đi ngắn nhất giữa hai địa điểm
- Bản đồ campus được mô hình hóa dưới dạng weighted graph
- Mỗi node đại diện cho một tòa nhà hoặc địa điểm
- Mỗi edge đại diện cho một đường nối giữa hai địa điểm
- Trọng số của edge có thể là khoảng cách, thời gian di chuyển, hoặc chi phí ước lượng
- Backend sẽ có một hàm Python hiện thực thuật toán tìm đường ngắn nhất

Yêu cầu hệ thống:
- Có giao diện web đơn giản để người dùng chọn điểm đi và điểm đến
- Có backend xử lý logic tìm đường
- Có thể mở rộng sau này để hỗ trợ nhiều loại trọng số khác nhau, ví dụ: khoảng cách, thời gian đi bộ, hoặc đường ưu tiên
- Dễ bảo trì, dễ đọc, phù hợp cho một dự án học tập nhưng vẫn nên bám sát tư duy thiết kế hệ thống thực tế
- Ưu tiên kiến trúc rõ ràng hơn là tối ưu quá sớm
- Nếu cần, có thể giả định dữ liệu campus ở quy mô nhỏ đến trung bình

Từ bối cảnh trên, hãy giúp tôi theo các bước sau:
1. Đề xuất kiến trúc tổng thể của hệ thống
   - Phân tách các thành phần chính: frontend, backend, data model, routing logic
   - Mô tả luồng dữ liệu từ lúc người dùng nhập thông tin đến lúc trả kết quả

2. Đề xuất tech stack phù hợp
   - Gợi ý công nghệ cho frontend, backend, cách lưu dữ liệu graph
   - Giải thích vì sao lựa chọn đó hợp lý với phạm vi bài toán

3. Làm rõ phần thuật toán và dữ liệu
   - Giải thích Dijkstra phù hợp ở điểm nào
   - Nêu các giả định quan trọng của bài toán
   - Chỉ ra khi nào Dijkstra là lựa chọn tốt, khi nào nên cân nhắc hướng khác

4. Phân tích trade-offs nếu có nhiều lựa chọn thiết kế
   - Ví dụ: frontend đơn giản vs full-featured
   - lưu graph trong code, file JSON, hay database
   - backend monolithic đơn giản vs tách service rõ ràng
   - ưu tiên tính đơn giản, khả năng mở rộng, hay hiệu năng

5. Nếu còn thiếu thông tin quan trọng, hãy hỏi tôi trước khi tiếp tục
   - Không tự ý giả định những phần có thể ảnh hưởng lớn đến thiết kế
   - Hãy liệt kê ngắn gọn các câu hỏi cần làm rõ trước

Trả lời theo hướng practical, dễ hiểu, có cấu trúc rõ ràng và ưu tiên tư duy của một senior engineer đang hướng dẫn một team junior.
"""

PROMPT_REVIEW = """Đây là đoạn code Dijkstra tôi đang dùng. 
Nếu số lượng tòa nhà tăng lên hàng ngàn node, bottleneck hiệu năng nằm ở đâu? 
Hãy phân tích time complexity, giả định của thuật toán, và những edge case cần lưu ý."""

PROMPT_REFACTOR = """Dựa trên review trước đó, hãy đề xuất 2 hướng refactor để cải thiện hiệu năng, nêu rõ ưu/nhược điểm. 
Sau đó chọn phương án phù hợp nhất cho Python và viết lại hàm bằng cấu trúc dữ liệu tốt hơn. 
Cuối cùng giải thích vì sao phương án đó nhanh hơn."""

PROMPT_TEST = """Hãy tạo các test case để kiểm tra thuật toán này.
Dựa trên bài toán Campus Navigator và hàm Python hiện tại dùng thuật toán tìm đường ngắn nhất, hãy giúp tôi thiết kế bộ test để xác nhận lời giải vẫn đúng sau khi tối ưu.
Yêu cầu:
- Xác định các nhóm test quan trọng cần có
- Bao gồm: normal cases, edge cases, invalid inputs, và regression tests
- Với mỗi test case, hãy nêu:
  1. Mục tiêu kiểm tra
  2. Input mẫu
  3. Kết quả mong đợi (output)
  4. Vì sao test này quan trọng

Ngoài ra:
- Hãy chỉ ra những giả định nào của thuật toán cần được kiểm chứng bằng test
- Nếu có trường hợp nào dễ bị bỏ sót sau khi refactor hoặc tối ưu hiệu năng, hãy nhấn mạnh
- Nếu thông tin hiện tại chưa đủ để thiết kế test chính xác, hãy hỏi tôi trước khi tiếp tục
- Cuối cùng, hãy viết code Python để thực thi các test case này một cách tự động và báo cáo kết quả rõ ràng."""


# ==========================================
# UI HELPERS
# ==========================================

def draw_campus(graph: Graph, highlighted_path: List[Node] | None = None, compact: bool = False) -> None:
    highlighted_path = highlighted_path or []
    highlighted_edges = {
        tuple(sorted((highlighted_path[idx], highlighted_path[idx + 1])))
        for idx in range(len(highlighted_path) - 1)
    }

    width = 640
    height = 420
    node_radius = 24
    edge_width = 4
    highlight_width = 7
    font_size = 12
    label_font_size = 11

    if compact:
        width = 420
        height = 360
        node_radius = 18
        edge_width = 3
        highlight_width = 5
        font_size = 10
        label_font_size = 9

    svg_parts: List[str] = [
        f'<svg width="100%" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{width}" height="{height}" fill="#f8fafc" rx="18" />',
    ]

    for u, v, weight in CAMPUS_EDGES:
        x1, y1 = CAMPUS_POSITIONS[u]
        x2, y2 = CAMPUS_POSITIONS[v]
        px1, py1 = x1 * 100, height - y1 * 80
        px2, py2 = x2 * 100, height - y2 * 80
        key = tuple(sorted((u, v)))
        stroke = "#2563eb" if key in highlighted_edges else "#94a3b8"
        current_width = highlight_width if key in highlighted_edges else edge_width
        svg_parts.append(
            f'<line x1="{px1}" y1="{py1}" x2="{px2}" y2="{py2}" stroke="{stroke}" stroke-width="{current_width}" stroke-linecap="round" />'
        )
        mx, my = (px1 + px2) / 2, (py1 + py2) / 2
        weight_box_w = 28 if compact else 32
        weight_box_h = 18 if compact else 20
        svg_parts.append(
            f'<rect x="{mx - weight_box_w / 2}" y="{my - 12}" width="{weight_box_w}" height="{weight_box_h}" rx="6" fill="#ffffff" opacity="0.95" />'
        )
        svg_parts.append(
            f'<text x="{mx}" y="{my + 3}" text-anchor="middle" font-size="{font_size}" fill="#0f172a">{weight}</text>'
        )

    for node, (x, y) in CAMPUS_POSITIONS.items():
        px, py = x * 100, height - y * 80
        is_highlighted = node in highlighted_path
        fill = "#2563eb" if is_highlighted else "#ffffff"
        text_fill = "#ffffff" if is_highlighted else "#0f172a"
        stroke = "#1d4ed8" if is_highlighted else "#334155"
        svg_parts.append(
            f'<circle cx="{px}" cy="{py}" r="{node_radius}" fill="{fill}" stroke="{stroke}" stroke-width="3" />'
        )
        svg_parts.append(
            f'<text x="{px}" y="{py + 4}" text-anchor="middle" font-size="{label_font_size}" fill="{text_fill}">{node}</text>'
        )

    svg_parts.append("</svg>")
    st.markdown("".join(svg_parts), unsafe_allow_html=True)



def render_route_result(title: str, result: RouteResult, optimized: bool) -> None:
    if optimized:
        st.success(title)
    else:
        st.info(title)

    if result.found:
        st.write(f"Đường đi: {' → '.join(result.path)}")
        metric_label = "Tổng chi phí"
        metric_value = int(result.distance)
    else:
        st.write("Không có đường đi giữa hai địa điểm đã chọn.")
        metric_label = "Tổng chi phí"
        metric_value = "N/A"

    st.metric(metric_label, metric_value)
    st.caption(f"Số node đã duyệt: {result.visited_count}")



def render_step_intro() -> None:
    st.header("0. Giới thiệu bài toán")
    st.write(
        "Campus Navigator mô phỏng bài toán tìm đường đi ngắn nhất giữa các tòa nhà trong trường đại học. "
        "App này không chỉ minh họa thuật toán Dijkstra mà còn minh họa cách dùng Gemini theo workflow 6 bước."
    )
    st.markdown(
        """
**Input:** điểm bắt đầu, điểm đích  
**Output:** quãng đường ngắn nhất và lộ trình tương ứng  
**Mục tiêu demo:** review logic, refactor, benchmark, test, rồi mới ra quyết định kỹ thuật
"""
    )



def render_step_context() -> None:
    st.header("1. Cung cấp context")
    st.write("Khán giả có thể copy prompt dưới đây để yêu cầu Gemini hiểu đúng bài toán trước khi gợi ý thay đổi.")
    st.code(PROMPT_CONTEXT, language="text")



def render_step_review() -> None:
    st.header("2. Review logic")
    st.write("Phiên bản ban đầu đúng logic cơ bản, nhưng dùng list + sort ở mỗi vòng lặp nên sẽ kém hiệu quả khi graph lớn.")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Prompt review")
        st.code(PROMPT_REVIEW, language="text")
    with col2:
        st.subheader("Code ban đầu")
        st.code(
            """def dijkstra(graph, start, target):
    dist = {start: 0}
    visited = set()
    q = [start]

    while q:
        q.sort(key=lambda node: dist.get(node, float('inf')))
        u = q.pop(0)
        if u == target:
            break
        if u in visited:
            continue
        visited.add(u)

        for v, weight in graph.get(u, []):
            if v in visited:
                continue
            alt = dist.get(u, float('inf')) + weight
            if alt < dist.get(v, float('inf')):
                dist[v] = alt
                if v not in q:
                    q.append(v)

    return dist.get(target, float('inf'))""",
            language="python",
        )



def render_step_refactor() -> None:
    st.header("3. Refactor")
    st.write("Refactor tốt không chỉ làm code nhanh hơn mà còn làm code dễ kiểm chứng hơn.")
    st.code(PROMPT_REFACTOR, language="text")

    st.subheader("Các cải tiến đã áp dụng trong bản refactor")
    st.markdown(
        """
- Tách domain model (`Graph`, `RouteResult`) khỏi phần UI.
- Cho thuật toán trả về cả `distance` lẫn `path` để phù hợp bài toán Campus Navigator.
- Thêm validate input và xử lý trường hợp không có đường đi.
- Giữ lại cả bản cũ và bản mới để benchmark / regression test.
- Chuẩn hóa benchmark bằng seed cố định và nhiều lần chạy.
"""
    )



def render_step_benchmark() -> None:
    st.header("4. Benchmark")
    st.write("Chỉ gọi là tối ưu khi bạn đo được bằng số liệu.")

    if is_mobile:
        benchmark_preset = st.selectbox(
            "Chế độ benchmark",
            ["Nhẹ cho điện thoại", "Chuẩn workshop", "Nặng để thấy chênh lệch"],
            index=0,
        )
        if benchmark_preset == "Nhẹ cho điện thoại":
            node_count, edge_count, runs = 500, 1500, 5
        elif benchmark_preset == "Chuẩn workshop":
            node_count, edge_count, runs = 1500, 4500, 7
        else:
            node_count, edge_count, runs = 3000, 9000, 7
        st.caption(f"Nodes: {node_count} • Edges: {edge_count} • Runs: {runs}")
    else:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            node_count = st.slider("Số nodes", 200, 5000, 2000, 100)
        with col_b:
            edge_count = st.slider("Số edges", 500, 15000, 6000, 100)
        with col_c:
            runs = st.slider("Số lần đo", 3, 15, 7)

    if st.button("🚀 Chạy benchmark", use_container_width=True):
        graph = generate_random_graph(node_count, edge_count, seed=42)
        start, target = "0", str(node_count - 1)

        with st.spinner("Đang benchmark cả 2 phiên bản..."):
            old_stats = benchmark_algorithm(dijkstra_list_based, graph, start, target, runs=runs)
            new_stats = benchmark_algorithm(dijkstra_heap_based, graph, start, target, runs=runs)

        same_answer = old_stats["distance"] == new_stats["distance"]
        speedup = old_stats["median"] / new_stats["median"] if new_stats["median"] > 0 else float("inf")

        c1, c2 = st.columns(2)
        with c1:
            st.error("🐢 List + sort")
            st.metric("Median", f"{old_stats['median']:.6f}s")
            st.metric("Best", f"{old_stats['best']:.6f}s")
            st.metric("Worst", f"{old_stats['worst']:.6f}s")
        with c2:
            st.success("⚡ heapq")
            st.metric("Median", f"{new_stats['median']:.6f}s")
            st.metric("Best", f"{new_stats['best']:.6f}s")
            st.metric("Worst", f"{new_stats['worst']:.6f}s")

        st.info(f"Kết quả giống nhau: {'Có' if same_answer else 'Không'}")
        st.success(f"Speedup theo median: {speedup:.2f}x")



def render_step_tests() -> None:
    st.header("5. Design test")
    st.write("Sau refactor, cần chứng minh thuật toán vẫn đúng bằng test rõ ràng.")
    st.code(PROMPT_TEST, language="text")

    if st.button("✅ Chạy self-check", use_container_width=True):
        results = run_self_checks()
        passed = sum(1 for row in results if row["Status"] == "PASS")
        st.success(f"Đã pass {passed}/{len(results)} test.")
        st.table(results)



def render_step_decision() -> None:
    st.header("6. Technical decision")
    st.markdown(
        """
**Giải pháp chọn:** dùng `heapq` cho bản production/demo chính.  
**Vì sao chọn:** nhanh hơn rõ rệt khi graph lớn, vẫn giữ được tính đúng đắn, và là cấu trúc dữ liệu chuẩn cho Dijkstra trong Python.  
**Rủi ro còn lại:** benchmark vẫn phụ thuộc shape của graph; app hiện mới là demo trong bộ nhớ, chưa có persistence hoặc API riêng.  
**Kết luận workshop:** thay đổi kỹ thuật tốt phải giải thích được, đo được, và kiểm tra được.
"""
    )


# ==========================================
# STREAMLIT APP
# ==========================================
st.set_page_config(page_title="Campus Navigator - Gemini Workshop Demo", layout="centered")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 980px;
    }
    .stButton > button {
        width: 100%;
        min-height: 2.8rem;
        border-radius: 0.8rem;
        font-weight: 600;
    }
    .stSelectbox label, .stRadio label {
        font-weight: 600;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.8rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        h1 {
            font-size: 1.6rem !important;
        }
        h2 {
            font-size: 1.2rem !important;
        }
        h3 {
            font-size: 1.05rem !important;
        }
        p, li, label {
            font-size: 0.95rem !important;
        }
        code {
            white-space: pre-wrap !important;
            word-break: break-word !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("👨‍💻 Campus Navigator — Gemini Workshop Demo")
st.caption("Demo workflow: Context → Review → Refactor → Benchmark → Test → Technical Decision")

is_mobile = st.query_params.get("mobile", "0") == "1"

st.sidebar.title("🚀 Quy trình 6 bước")
step = st.sidebar.radio(
    "Chọn bước",
    [
        "0. Giới thiệu bài toán",
        "1. Cung cấp context",
        "2. Review logic",
        "3. Refactor",
        "4. Benchmark",
        "5. Design test",
        "6. Technical decision",
    ],
)
mode = st.sidebar.segmented_control("Chế độ", options=["Audience", "Workshop"], default="Workshop")
st.sidebar.markdown("---")
st.sidebar.write("Mẹo: khán giả có thể copy prompt và so sánh trực tiếp phản hồi của Gemini với kết quả trong app.")

campus_graph = build_campus_graph()
nodes = campus_graph.nodes()

st.subheader("Campus Navigator")
start_node = st.selectbox("Điểm bắt đầu", options=nodes, index=0)
target_node = st.selectbox("Điểm đích", options=nodes, index=min(1, len(nodes) - 1))
list_route_result = dijkstra_list_based(campus_graph, start_node, target_node)
heap_route_result = dijkstra_heap_based(campus_graph, start_node, target_node)

highlight_mode = st.segmented_control(
    "Hiển thị sơ đồ theo thuật toán",
    options=["Trước tối ưu", "Sau tối ưu"],
    default="Sau tối ưu",
)
route_result = heap_route_result if highlight_mode == "Sau tối ưu" else list_route_result

if list_route_result.found and heap_route_result.found:
    same_route = (
        list_route_result.distance == heap_route_result.distance
        and list_route_result.path == heap_route_result.path
    )
    st.caption(
        "Hai thuật toán cho cùng kết quả." if same_route else "Hai thuật toán đang cho kết quả khác nhau."
    )

show_stacked_layout = is_mobile

if show_stacked_layout:
    render_route_result("Trước tối ưu: List + sort", list_route_result, optimized=False)
    render_route_result("Sau tối ưu: heapq", heap_route_result, optimized=True)
    draw_campus(campus_graph, route_result.path, compact=True)
else:
    left_col, right_col = st.columns([1, 1.35])
    with left_col:
        result_col1, result_col2 = st.columns(2)
        with result_col1:
            render_route_result("Trước tối ưu: List + sort", list_route_result, optimized=False)
        with result_col2:
            render_route_result("Sau tối ưu: heapq", heap_route_result, optimized=True)
    with right_col:
        draw_campus(campus_graph, route_result.path, compact=False)

st.markdown("---")

if mode == "Audience":
    st.info(
        "Chế độ Audience chỉ hiển thị kết quả và benchmark để phù hợp trình diễn live. "
        "Chuyển sang Workshop mode để xem prompt, code và self-check."
    )
    render_step_benchmark()
else:
    if step == "0. Giới thiệu bài toán":
        render_step_intro()
    elif step == "1. Cung cấp context":
        render_step_context()
    elif step == "2. Review logic":
        render_step_review()
    elif step == "3. Refactor":
        render_step_refactor()
    elif step == "4. Benchmark":
        render_step_benchmark()
    elif step == "5. Design test":
        render_step_tests()
    elif step == "6. Technical decision":
        render_step_decision()

st.markdown("---")
with st.expander("Xem code refactor rút gọn cho Dijkstra heap-based"):
    st.code(
        """def dijkstra_heap_based(graph, start, target):
    dist = {start: 0.0}
    previous = {}
    visited = set()
    pq = [(0.0, start)]

    while pq:
        current_dist, current = heapq.heappop(pq)
        if current in visited:
            continue
        visited.add(current)
        if current == target:
            break

        for neighbor, weight in graph.neighbors(current):
            if neighbor in visited:
                continue
            new_cost = current_dist + weight
            if new_cost < dist.get(neighbor, float('inf')):
                dist[neighbor] = new_cost
                previous[neighbor] = current
                heapq.heappush(pq, (new_cost, neighbor))

    return dist.get(target, float('inf'))""",
        language="python",
    )