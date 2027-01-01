//! Projects buffered steps into Cursor Conversation turns.
use std::time::Duration;

use prost::Message;

use crate::{
    cursor::{
        checkpoint::PendingSteps, protocol::proto::agent::v1 as pb,
        services::blob_sync::BlobSynchronizer,
    },
    store::{BlobEdge, BlobId},
    Error, Result,
};

use super::CheckpointBuilder;

const CHILD_BLOB_FETCH_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone)]
pub(super) struct TurnFrontier {
    pub(super) preceding: Vec<BlobId>,
    pub(super) current_id: Option<BlobId>,
    pub(super) current: pb::AgentConversationTurnStructure,
}

fn append_step(
    turn: &mut pb::AgentConversationTurnStructure,
    step: &pb::ConversationStep,
    id: BlobId,
) -> Result<()> {
    if matches!(
        step.message,
        Some(pb::conversation_step::Message::AssistantMessage(_))
    ) {
        let index = u32::try_from(turn.steps.len())
            .map_err(|_| Error::Protocol("Cursor assistant step index overflow".into()))?;
        turn.assistant_text_step_indices.push(index);
    }
    turn.steps.push(id.as_bytes().to_vec());
    Ok(())
}

fn read_image_edges(step: &pb::ConversationStep) -> Result<Vec<BlobEdge>> {
    let Some(pb::conversation_step::Message::ToolCall(call)) = &step.message else {
        return Ok(Vec::new());
    };
    let Some(pb::tool_call::Tool::ReadToolCall(read)) = &call.tool else {
        return Ok(Vec::new());
    };
    let Some(pb::read_tool_result::Result::Success(success)) = read
        .result
        .as_ref()
        .and_then(|result| result.result.as_ref())
    else {
        return Ok(Vec::new());
    };
    let mut edges = Vec::new();
    let path = "tool_call.read_tool_call.result.success";
    if let Some(pb::read_tool_success::Output::DataBlobId(id)) = &success.output {
        edges.push(BlobEdge {
            child: BlobId::from_bytes(id)?,
            field_name: format!("{path}.data_blob_id"),
        });
    }
    for (index, id) in success.page_image_blob_ids.iter().enumerate() {
        edges.push(BlobEdge {
            child: BlobId::from_bytes(id)?,
            field_name: format!("{path}.page_image_blob_ids[{index}]"),
        });
    }
    Ok(edges)
}

// `blob_edges` has foreign keys to `blobs`, so an edge whose child was never
// cached locally (for example the children of a Turn wrapper received from the
// client via `cache_received`) makes the whole checkpoint transaction fail with
// `FOREIGN KEY constraint failed`. Try the client cache first, then keep only
// edges whose child Blob actually exists.
async fn verified_edges(sync: &BlobSynchronizer, edges: Vec<BlobEdge>) -> Vec<BlobEdge> {
    let mut verified = Vec::with_capacity(edges.len());
    for edge in edges {
        match sync
            .get_with_timeout(&edge.child, CHILD_BLOB_FETCH_TIMEOUT)
            .await
        {
            Ok(Some(_)) => verified.push(edge),
            Ok(None) => tracing::debug!(
                child_blob_id = %edge.child.to_base64(),
                field_name = %edge.field_name,
                "Skipping checkpoint edge to missing Blob"
            ),
            Err(error) => tracing::debug!(
                child_blob_id = %edge.child.to_base64(),
                field_name = %edge.field_name,
                %error,
                "Skipping checkpoint edge whose Blob could not be fetched"
            ),
        }
    }
    verified
}

impl CheckpointBuilder {
    pub(super) async fn project_turns(
        &mut self,
        mode: i32,
        presentation: &PendingSteps,
    ) -> Result<Vec<BlobId>> {
        self.ensure_turn(mode).await?;
        let Some(turn) = self.turn.as_mut() else {
            return self
                .base
                .turns
                .iter()
                .map(|id| BlobId::from_bytes(id))
                .collect();
        };
        let changed = !presentation.steps.is_empty();
        for step in &presentation.steps {
            let mut encoded = Vec::new();
            step.encode(&mut encoded)?;
            let edges = verified_edges(&self.sync, read_image_edges(step)?).await;
            let id = self.sync.persist(&encoded, &edges).await?;
            append_step(&mut turn.current, step, id)?;
        }
        if changed || turn.current_id.is_none() {
            let wrapper = pb::ConversationTurnStructure {
                turn: Some(
                    pb::conversation_turn_structure::Turn::AgentConversationTurn(
                        turn.current.clone(),
                    ),
                ),
            };
            let mut encoded = Vec::new();
            wrapper.encode(&mut encoded)?;
            let mut edges = Vec::with_capacity(turn.current.steps.len() + 1);
            edges.push(BlobEdge {
                child: BlobId::from_bytes(&turn.current.user_message)?,
                field_name: "agent_conversation_turn.user_message".into(),
            });
            for (index, raw_id) in turn.current.steps.iter().enumerate() {
                edges.push(BlobEdge {
                    child: BlobId::from_bytes(raw_id)?,
                    field_name: format!("agent_conversation_turn.steps[{index}]"),
                });
            }
            let edges = verified_edges(&self.sync, edges).await;
            turn.current_id = Some(self.sync.persist(&encoded, &edges).await?);
        }
        let mut ids = turn.preceding.clone();
        ids.push(
            turn.current_id
                .clone()
                .ok_or_else(|| Error::Protocol("Cursor current Turn has no BlobID".into()))?,
        );
        Ok(ids)
    }

    async fn ensure_turn(&mut self, mode: i32) -> Result<()> {
        if self.turns_initialized {
            return Ok(());
        }
        self.turns_initialized = true;
        let base_ids = self
            .base
            .turns
            .iter()
            .map(|id| BlobId::from_bytes(id))
            .collect::<Result<Vec<_>>>()?;
        if let Some(mut user) = self.turn_user.clone() {
            user.mode = mode;
            let mut encoded = Vec::new();
            user.encode(&mut encoded)?;
            let user_id = self.sync.persist(&encoded, &[]).await?;
            self.turn = Some(TurnFrontier {
                preceding: base_ids,
                current_id: None,
                current: pb::AgentConversationTurnStructure {
                    user_message: user_id.as_bytes().to_vec(),
                    user_message_id: (!user.message_id.trim().is_empty())
                        .then(|| user.message_id.trim().to_owned()),
                    request_id: Some(self.sync.request_id().into()),
                    thread_id: user.thread_id,
                    assistant_text_steps_recorded: Some(true),
                    ..Default::default()
                },
            });
            return Ok(());
        }
        let Some((current_id, preceding)) = base_ids.split_last() else {
            return Ok(());
        };
        let data = self.sync.get(current_id).await?.ok_or_else(|| {
            Error::Protocol(format!(
                "missing current Turn Blob {}",
                current_id.to_base64()
            ))
        })?;
        let wrapper = pb::ConversationTurnStructure::decode(data.as_slice())?;
        let Some(pb::conversation_turn_structure::Turn::AgentConversationTurn(current)) =
            wrapper.turn
        else {
            return Err(Error::Protocol(
                "current Cursor Turn is not an agent conversation turn".into(),
            ));
        };
        self.turn = Some(TurnFrontier {
            preceding: preceding.to_vec(),
            current_id: Some(current_id.clone()),
            current,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appended_text_uses_absolute_step_indices_without_certifying_legacy_steps() {
        let mut turn = pb::AgentConversationTurnStructure {
            steps: vec![vec![1; 32]],
            assistant_text_step_indices: vec![0],
            ..Default::default()
        };
        for message in [
            pb::conversation_step::Message::ThinkingMessage(Default::default()),
            pb::conversation_step::Message::AssistantMessage(Default::default()),
        ] {
            let step = pb::ConversationStep {
                message: Some(message),
            };
            append_step(&mut turn, &step, BlobId::digest(&step.encode_to_vec())).unwrap();
        }
        assert_eq!(turn.assistant_text_step_indices, [0, 2]);
        assert_eq!(turn.assistant_text_steps_recorded, None);
    }

    #[test]
    fn read_step_links_the_image_and_each_page_blob() {
        let success = pb::ReadToolSuccess {
            output: Some(pb::read_tool_success::Output::DataBlobId(vec![1; 32])),
            page_image_blob_ids: vec![vec![2; 32], vec![3; 32]],
            ..Default::default()
        };
        let read = pb::ReadToolCall {
            args: None,
            result: Some(pb::ReadToolResult {
                result: Some(pb::read_tool_result::Result::Success(success)),
            }),
        };
        let step = pb::ConversationStep {
            message: Some(pb::conversation_step::Message::ToolCall(pb::ToolCall {
                tool: Some(pb::tool_call::Tool::ReadToolCall(read)),
                ..Default::default()
            })),
        };
        let edges = read_image_edges(&step).unwrap();
        assert_eq!(edges.len(), 3);
        assert_eq!(edges[0].child.as_bytes(), &[1; 32]);
        assert!(edges[0].field_name.ends_with(".data_blob_id"));
        assert_eq!(edges[2].child.as_bytes(), &[3; 32]);
        assert!(edges[2].field_name.ends_with(".page_image_blob_ids[1]"));
    }
}
