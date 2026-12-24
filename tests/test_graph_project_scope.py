"""프로젝트 범위 쿼리 계약. Neo4j 구문 실행이나 실제 검색 품질을 검증하지 않는다."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from lineage import config, graph


class GraphProjectScopeTest(unittest.TestCase):
    def test_index_queries_scope_rows_and_preserve_candidate_bounds(self):
        for query in (graph.VECTOR_CTX, graph.VECTOR_PAPER):
            self.assertIn("$k, $v", query)
            self.assertIn("node.project = $project", query)
        self.assertIn("c.project = $project", graph.VECTOR_CHUNK)
        self.assertIn("c.project = $project AND ($ids IS NULL OR c.pid IN $ids)", graph.WORD_CHUNK)
        self.assertIn("{limit: $pool}", graph.WORD_CHUNK)
        self.assertIn("ORDER BY score DESC, c.chunk_id ASC LIMIT $k", graph.WORD_CHUNK)
        self.assertIn(":Page {project:$project}", graph.SCOPED_CHUNK)

    def test_context_and_relationship_endpoints_are_scoped(self):
        for query in (graph.EDGES_FROM, graph.EDGES_TO, graph.LINEAGE_INCOMING,
                      graph.LINEAGE_OUTGOING, graph.CONTEXT_TEXTS, graph.VECTOR_CTX):
            self.assertGreaterEqual(query.count("project:$project"), 2)
            self.assertNotIn("{{", query)
        for query in (graph.AUTHORS_OF, graph.PAPERS_BY_AUTHOR, graph.SHARED_AUTHORS):
            self.assertIn(":Author {", query)
            self.assertGreaterEqual(query.count("project:$project"), 2)

    def test_live_read_wrapper_binds_canonical_project_parameter(self):
        tx = Mock()
        tx.run.return_value = SimpleNamespace(data=lambda: [{"pid": "paper"}])
        session = SimpleNamespace(execute_read=lambda operation: operation(tx))
        with patch.object(graph, "record_query", return_value=nullcontext({})), \
             patch.object(graph.tracing, "span", return_value=nullcontext()):
            self.assertEqual(graph.fetch(session, "paper", graph.PAPER_INFO, ids=["paper"], project="other"),
                             [{"pid": "paper"}])
            tx.run.assert_called_once_with(graph.PAPER_INFO, ids=["paper"], project=config.PROJECT_TAG)
            graph.fetch(session, "index", graph.CHUNK_INDEX)
            tx.run.assert_called_with(graph.CHUNK_INDEX)
