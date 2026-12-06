package examples.balls.neuro

import chisel3._
import chisel3.util._
import chisel3.experimental.hierarchy.{instantiable, public}
import framework.acc.balldomain.configs.BallDomainParam
import framework.acc.frontend.configs.FrontendParam
import framework.acc.memdomain.configs.MemDomainParam

/** Event-Driven Shared-Bank SNN Ball with 2D Event Convolution AGU (AerConvBall).
  *
  * Uses a 1R1W SyncReadMem (3 KB, maps to Xilinx BRAM / ASIC SRAM macro) with
  * 1-cycle RAW forwarding bypass to eliminate register-file explosion while
  * preserving 1-cycle/tap pipelined throughput and 0 KB private weight SRAM.
  */
@instantiable
class AerConvBall(fp: FrontendParam, mp: MemDomainParam, bp: BallDomainParam, id: Int)
    extends Module {
  private val mapping = bp.balls.find(_.id == id).get
  require(mapping.inBW == 2 && mapping.outBW == 1, "AerConvBall requires inBW=2, outBW=1")
  require(mp.bankWidth == 128, "AerConvBall requires 128-bit bank width")

  @public val blink = IO(new framework.acc.balldomain.ball.blink.BlinkIO(fp, mp, bp, id))
  private val io    = blink

  private val laneWidth = 32
  private val maxPixels = 64 // 8x8 output spatial tile
  private val vmRowBits = laneWidth * 12

  // 3 KB synchronous 1R1W SRAM (64 x 384-bit -> maps cleanly to BRAM / SRAM macro)
  val vmTile  = SyncReadMem(maxPixels, UInt(vmRowBits.W))
  val thresh  = RegInit(VecInit(Seq.fill(laneWidth)(1.U(12.W))))
  val leakVal = RegInit(VecInit(Seq.fill(laneWidth)(0.U(7.W))))

  val classCounts  = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  val outputSpikes = RegInit(0.U(32.W))

  val sIdle :: sResetTile :: sLoadCfg :: sStream :: sDrainWeights :: sFireRead :: sFireAndLeak :: sEnqueueSpikes :: sFlushAer :: sWaitFlushAer :: sWriteOut :: sWaitWrite :: sComplete :: Nil =
    Enum(13)
  val state = RegInit(sIdle)

  val reqReg        = Reg(new framework.acc.balldomain.ball.blink.BallCommand(fp, mp))
  val numNeuronsReg = RegInit(32.U(6.W))
  val numHiddenReg  = RegInit(0.U(6.W))

  // 2D Event Conv AGU configuration
  val convModeReg    = RegInit(false.B)
  val kernelSizeReg  = RegInit(3.U(3.W))
  val padReg         = RegInit(1.U(2.W))
  val stride2Reg     = RegInit(false.B)
  val tileWMinus1Reg = RegInit(7.U(3.W))
  val tileHMinus1Reg = RegInit(7.U(3.W))

  val kxReg     = RegInit(0.U(3.W))
  val kyReg     = RegInit(0.U(3.W))
  val pixIdxReg = RegInit(0.U(6.W))

  // Config load counters
  val cfgTotalBeats = RegInit(0.U(8.W))
  val cfgReqIdx     = RegInit(0.U(8.W))
  val cfgRespIdx    = RegInit(0.U(8.W))
  val cfgBaseRow    = RegInit(0.U(16.W))

  // Bucket execution parameters
  val aerTotalReg   = RegInit(0.U(16.W))
  val aerIssuedReg  = RegInit(0.U(16.W))
  val aerBaseRow    = RegInit(0.U(16.W))
  val wBaseRow      = RegInit(0.U(16.W))
  val outBaseRow    = RegInit(0.U(16.W))
  val emitAerOutReg = RegInit(false.B)
  val deferFireReg  = RegInit(false.B)

  // Double-buffered AER prefetch on bankRead(0)
  val aerBeatIdx          = RegInit(0.U(16.W))
  val aerSubIdx           = RegInit(0.U(3.W))
  val aerBeatValid        = RegInit(false.B)
  val aerBeatData         = Reg(UInt(128.W))
  val aerNextValid        = RegInit(false.B)
  val aerNextData         = Reg(UInt(128.W))
  val aerPrefetchInFlight = RegInit(false.B)

  // In-flight destination pixel FIFO aligned 1:1 with bankRead(1) weight requests
  val dstPixQ     = Module(new Queue(UInt(6.W), 16))
  val fireMaskReg = RegInit(0.U(laneWidth.W))

  // 1-cycle SyncReadMem update pipeline + RAW forwarding register
  val updValid    = RegInit(false.B)
  val updPix      = RegInit(0.U(6.W))
  val updWData    = Reg(UInt(128.W))
  val lastWrValid = RegInit(false.B)
  val lastWrPix   = RegInit(0.U(6.W))
  val lastWrData  = Reg(UInt(vmRowBits.W))

  // Single 1R1W port wires for vmTile
  val vmRdEn   = WireDefault(false.B)
  val vmRdAddr = WireDefault(0.U(6.W))
  val vmRdData = vmTile.read(vmRdAddr, vmRdEn)

  val vmWrEn   = WireDefault(false.B)
  val vmWrAddr = WireDefault(0.U(6.W))
  val vmWrData = WireDefault(0.U(vmRowBits.W))
  when(vmWrEn) {
    vmTile.write(vmWrAddr, vmWrData)
  }

  // Output AER packing buffer (8 x 16-bit events per 128-bit beat)
  val aerOutBuf      = RegInit(VecInit(Seq.fill(8)(0.U(16.W))))
  val aerOutCnt      = RegInit(0.U(4.W))
  val aerOutBeatIdx  = RegInit(0.U(16.W))
  val aerOutTotal    = RegInit(0.U(32.W))
  val aerFlushFinal  = RegInit(false.B)
  val aerResumeState = RegInit(sWriteOut)
  val wrBeatIdx      = RegInit(0.U(2.W))

  val funct7 = io.cmdReq.bits.funct
  val known  = funct7 === 8.U || funct7 === 17.U || funct7 === 55.U
  io.cmdReq.ready := state === sIdle

  when(io.cmdReq.fire) {
    assert(known, "AerConvBall: unsupported funct7")
    reqReg := io.cmdReq.bits
    val rs2 = io.cmdReq.bits.rs2
    when(funct7 === 8.U) {
      for (c <- 0 until 16) { classCounts(c) := 0.U }
      outputSpikes := 0.U
      pixIdxReg    := 0.U
      lastWrValid  := false.B
      state        := sResetTile
    }.elsewhen(funct7 === 17.U) {
      val nn  = rs2(5, 0)
      val cnt = rs2(23, 18)
      val kIn = rs2(27, 25)
      numNeuronsReg  := nn
      numHiddenReg   := rs2(14, 9)
      convModeReg    := rs2(24)
      kernelSizeReg  := Mux(kIn === 0.U, 3.U, kIn)
      padReg         := rs2(29, 28)
      stride2Reg     := rs2(30)
      tileWMinus1Reg := rs2(34, 32)
      tileHMinus1Reg := rs2(38, 36)
      cfgBaseRow     := rs2(62, 48)
      cfgTotalBeats  := (cnt +& 3.U) >> 2
      cfgReqIdx      := 0.U
      cfgRespIdx     := 0.U
      lastWrValid    := false.B
      state          := sLoadCfg
    }.elsewhen(funct7 === 55.U) {
      aerTotalReg         := rs2(15, 0)
      aerBaseRow          := rs2(31, 16)
      wBaseRow            := rs2(47, 32)
      emitAerOutReg       := rs2(48)
      deferFireReg        := rs2(49)
      outBaseRow          := rs2(61, 50)
      aerIssuedReg        := 0.U
      aerBeatIdx          := 0.U
      aerSubIdx           := 0.U
      aerBeatValid        := false.B
      aerNextValid        := false.B
      aerPrefetchInFlight := false.B
      kxReg               := 0.U
      kyReg               := 0.U
      pixIdxReg           := 0.U
      updValid            := false.B
      lastWrValid         := false.B
      aerOutCnt           := 0.U
      aerOutBeatIdx       := 0.U
      aerOutTotal         := 0.U
      aerFlushFinal       := false.B
      state               := Mux(rs2(15, 0) === 0.U, Mux(rs2(49), sComplete, sFireRead), sStream)
    }
  }

  // Clear vmTile (1 cycle in FC mode, 64 cycles in 8x8 Conv mode)
  when(state === sResetTile) {
    vmWrEn   := true.B
    vmWrAddr := pixIdxReg
    vmWrData := 0.U(vmRowBits.W)
    val lastResetPix = Mux(convModeReg, 63.U(6.W), 0.U(6.W))
    when(pixIdxReg === lastResetPix) {
      state := sComplete
    }.otherwise {
      pixIdxReg := pixIdxReg + 1.U
    }
  }

  // Port 0: bankRead(0) -> Config load OR Double-buffered AER prefetch
  val br0 = io.bankRead(0)
  br0.bank_id  := reqReg.op1_bank
  br0.rob_id   := reqReg.rob_id
  br0.group_id := reqReg.op1_group

  val aerTotalBeats   = (aerTotalReg +& 7.U) >> 3
  val aerWantPrefetch = (state === sStream) && !aerPrefetchInFlight && (!aerBeatValid || !aerNextValid) && (aerBeatIdx < aerTotalBeats)
  val aerConsumedLast = WireDefault(false.B)

  br0.io.req.valid     := (state === sLoadCfg && cfgReqIdx < cfgTotalBeats) || aerWantPrefetch
  br0.io.req.bits.addr := Mux(state === sLoadCfg, cfgBaseRow + cfgReqIdx, aerBaseRow + aerBeatIdx)
  br0.io.resp.ready    := (state === sLoadCfg) || aerPrefetchInFlight

  when(br0.io.req.fire) {
    when(state === sLoadCfg) {
      cfgReqIdx := cfgReqIdx + 1.U
    }.otherwise {
      aerPrefetchInFlight := true.B
    }
  }

  when(state === sLoadCfg && br0.io.resp.fire) {
    val data  = br0.io.resp.bits.data.asUInt
    val baseN = cfgRespIdx << 2
    for (k <- 0 until 4) {
      val nIdx = baseN + k.U
      val word = data(32 * k + 31, 32 * k)
      when(nIdx < laneWidth.U) {
        thresh(nIdx(4, 0))  := word(23, 12)
        leakVal(nIdx(4, 0)) := word(30, 24)
      }
    }
    cfgRespIdx := cfgRespIdx + 1.U
    when(cfgRespIdx + 1.U === cfgTotalBeats) {
      pixIdxReg := 0.U
      state     := sResetTile
    }
  }

  when(aerPrefetchInFlight && br0.io.resp.fire) {
    aerPrefetchInFlight := false.B
    aerBeatIdx          := aerBeatIdx + 1.U
    when(!aerBeatValid) {
      aerBeatData  := br0.io.resp.bits.data.asUInt
      aerBeatValid := true.B
      aerSubIdx    := 0.U
    }.elsewhen(!aerConsumedLast) {
      aerNextData  := br0.io.resp.bits.data.asUInt
      aerNextValid := true.B
    }
  }

  // Port 1: 2D Event Conv AGU + bankRead(1) Pipelined INT4 Weight Lookup
  val br1 = io.bankRead(1)
  br1.bank_id  := reqReg.op2_bank
  br1.rob_id   := reqReg.rob_id
  br1.group_id := reqReg.op2_group

  val curEv16       = (aerBeatData >> (aerSubIdx << 4))(15, 0)
  val isMarker      = curEv16(15)
  val canIssueEvent = (state === sStream) && aerBeatValid && (aerIssuedReg < aerTotalReg)

  val evX = curEv16(14, 11)
  val evY = curEv16(10, 7)
  val evC = curEv16(6, 0)

  val rawOx    = evX.zext +& padReg.zext - kxReg.zext
  val rawOy    = evY.zext +& padReg.zext - kyReg.zext
  val strideOk = !stride2Reg || (!rawOx(0) && !rawOy(0))
  val oxS      = Mux(stride2Reg, rawOx >> 1, rawOx)
  val oyS      = Mux(stride2Reg, rawOy >> 1, rawOy)
  val inBounds = strideOk && (oxS >= 0.S) && (oxS <= tileWMinus1Reg.zext) && (oyS >= 0.S) && (oyS <= tileHMinus1Reg.zext)

  val kLast     = kernelSizeReg - 1.U
  val isLastTap = !convModeReg || (kxReg === kLast && kyReg === kLast)
  val kSq       = Mux(kernelSizeReg === 1.U, 1.U(4.W), 9.U(4.W))
  val convWOff  = evC * kSq + kyReg * kernelSizeReg + kxReg
  val wAddr     = wBaseRow + Mux(convModeReg, convWOff, curEv16(11, 0))
  val dstPix    = Mux(convModeReg, Cat(oyS(2, 0), oxS(2, 0)), 0.U(6.W))

  val validTap      = canIssueEvent && !isMarker && (!convModeReg || inBounds)
  val skipTap       = canIssueEvent && !isMarker && convModeReg && !inBounds
  val issueWeightRd = validTap && dstPixQ.io.enq.ready

  br1.io.req.valid     := issueWeightRd
  br1.io.req.bits.addr := wAddr
  br1.io.resp.ready    := dstPixQ.io.deq.valid

  dstPixQ.io.enq.valid := br1.io.req.fire
  dstPixQ.io.enq.bits  := dstPix
  dstPixQ.io.deq.ready := br1.io.resp.fire

  val stepTap      = br1.io.req.fire || skipTap
  val advanceEvent = (canIssueEvent && isMarker) || (stepTap && isLastTap)

  when(stepTap && convModeReg) {
    when(kxReg === kLast) {
      kxReg := 0.U
      when(kyReg === kLast) {
        kyReg := 0.U
      }.otherwise {
        kyReg := kyReg + 1.U
      }
    }.otherwise {
      kxReg := kxReg + 1.U
    }
  }

  when(advanceEvent) {
    aerIssuedReg := aerIssuedReg + 1.U
    when(aerSubIdx === 7.U) {
      aerConsumedLast := true.B
      aerSubIdx       := 0.U
      when(aerNextValid) {
        aerBeatData  := aerNextData
        aerBeatValid := true.B
        aerNextValid := false.B
      }.elsewhen(aerPrefetchInFlight && br0.io.resp.fire) {
        aerBeatData  := br0.io.resp.bits.data.asUInt
        aerBeatValid := true.B
      }.otherwise {
        aerBeatValid := false.B
      }
    }.otherwise {
      aerSubIdx := aerSubIdx + 1.U
    }
  }

  // Stage 1: On weight response, issue SyncReadMem read for destination pixel
  when(br1.io.resp.fire) {
    vmRdEn   := true.B
    vmRdAddr := dstPixQ.io.deq.bits
    updValid := true.B
    updPix   := dstPixQ.io.deq.bits
    updWData := br1.io.resp.bits.data.asUInt
  }.otherwise {
    updValid := false.B
  }

  // Stage 2: Accumulate 32 INT4 weights with 1-cycle RAW forwarding bypass
  when(updValid) {
    val oldRow   = Mux(lastWrValid && (lastWrPix === updPix), lastWrData, vmRdData)
    val newLanes = Wire(Vec(laneWidth, SInt(12.W)))
    for (j <- 0 until laneWidth) {
      val curV   = oldRow(12 * j + 11, 12 * j).asSInt
      val w_j    = updWData(4 * j + 3, 4 * j).asSInt
      val sum13  = curV.pad(13) +& w_j.pad(13)
      val sumClamped = Mux(
        sum13 > 2047.S,
        2047.S(12.W),
        Mux(sum13 < -2048.S, -2048.S(12.W), sum13(11, 0).asSInt)
      )
      newLanes(j) := Mux(j.U < numNeuronsReg, sumClamped, curV)
    }
    val packedNew = newLanes.asUInt
    vmWrEn      := true.B
    vmWrAddr    := updPix
    vmWrData    := packedNew
    lastWrValid := true.B
    lastWrPix   := updPix
    lastWrData  := packedNew
  }.otherwise {
    lastWrValid := false.B
  }

  when(state === sStream && (aerIssuedReg >= aerTotalReg)) {
    state := sDrainWeights
  }

  when(state === sDrainWeights && !dstPixQ.io.deq.valid && !updValid) {
    when(deferFireReg) {
      state := sComplete
    }.otherwise {
      pixIdxReg := 0.U
      state     := sFireRead
    }
  }

  // Unified Fire + Reset + Leak across output tile (1-cycle SyncReadMem read)
  val maxActivePix = Mux(convModeReg, Cat(tileHMinus1Reg, tileWMinus1Reg), 0.U(6.W))

  when(state === sFireRead) {
    vmRdEn   := true.B
    vmRdAddr := pixIdxReg
    state    := sFireAndLeak
  }

  when(state === sFireAndLeak) {
    val curX      = pixIdxReg(2, 0)
    val curY      = pixIdxReg(5, 3)
    val pixOk     = !convModeReg || (curX <= tileWMinus1Reg && curY <= tileHMinus1Reg)
    val oldRow    = vmRdData
    val fires     = Wire(Vec(laneWidth, Bool()))
    val nextLanes = Wire(Vec(laneWidth, SInt(12.W)))

    for (j <- 0 until laneWidth) {
      val active = pixOk && (j.U < numNeuronsReg)
      val curV   = oldRow(12 * j + 11, 12 * j).asSInt
      val fired  = active && (curV >= 0.S) && (curV.asUInt >= thresh(j))
      fires(j) := fired
      val lk13  = leakVal(j).zext.pad(13)
      val posLk = curV.pad(13) - lk13
      val negLk = curV.pad(13) + lk13
      val leakedV = Mux(
        curV >= 0.S,
        Mux(posLk < 0.S, 0.S(12.W), posLk(11, 0).asSInt),
        Mux(negLk > 0.S, 0.S(12.W), negLk(11, 0).asSInt)
      )
      nextLanes(j) := Mux(active, Mux(fired, 0.S, leakedV), curV)
    }
    when(pixOk) {
      vmWrEn   := true.B
      vmWrAddr := pixIdxReg
      vmWrData := nextLanes.asUInt
    }
    val fMask = fires.asUInt
    when(fMask =/= 0.U) {
      fireMaskReg := fMask
      state       := sEnqueueSpikes
    }.elsewhen(pixIdxReg < maxActivePix) {
      pixIdxReg := pixIdxReg + 1.U
      state     := sFireRead
    }.otherwise {
      when(emitAerOutReg && (aerOutCnt > 0.U)) {
        aerFlushFinal := true.B
        state         := sFlushAer
      }.otherwise {
        wrBeatIdx := 0.U
        state     := sWriteOut
      }
    }
  }

  when(state === sEnqueueSpikes) {
    val nIdx = PriorityEncoder(fireMaskReg)
    val rem  = fireMaskReg & (fireMaskReg - 1.U)
    fireMaskReg := rem

    val hasMorePix = pixIdxReg < maxActivePix
    val pixX       = pixIdxReg(2, 0).pad(4)
    val pixY       = pixIdxReg(5, 3).pad(4)
    val outEv16    = Mux(convModeReg, Cat(0.U(1.W), pixX, pixY, nIdx.pad(7)), nIdx.pad(16))

    when(emitAerOutReg) {
      aerOutBuf(aerOutCnt(2, 0)) := outEv16
      aerOutTotal                := aerOutTotal + 1.U
      outputSpikes               := outputSpikes + 1.U
      when(aerOutCnt === 7.U) {
        aerOutCnt := 8.U
        when(rem === 0.U && hasMorePix) {
          pixIdxReg      := pixIdxReg + 1.U
          aerFlushFinal  := false.B
          aerResumeState := sFireRead
        }.elsewhen(rem === 0.U && !hasMorePix) {
          aerFlushFinal  := true.B
          aerResumeState := sWriteOut
        }.otherwise {
          aerFlushFinal  := false.B
          aerResumeState := sEnqueueSpikes
        }
        state := sFlushAer
      }.elsewhen(rem === 0.U) {
        aerOutCnt := aerOutCnt + 1.U
        when(hasMorePix) {
          pixIdxReg := pixIdxReg + 1.U
          state     := sFireRead
        }.otherwise {
          aerFlushFinal := true.B
          state         := sFlushAer
        }
      }.otherwise {
        aerOutCnt := aerOutCnt + 1.U
        state     := sEnqueueSpikes
      }
    }.otherwise {
      when(nIdx >= numHiddenReg) {
        val cls = nIdx - numHiddenReg
        when(cls < 16.U) {
          classCounts(cls(3, 0)) := classCounts(cls(3, 0)) + 1.U
        }
        outputSpikes := outputSpikes + 1.U
      }
      when(rem === 0.U) {
        when(hasMorePix) {
          pixIdxReg := pixIdxReg + 1.U
          state     := sFireRead
        }.otherwise {
          wrBeatIdx := 0.U
          state     := sWriteOut
        }
      }
    }
  }

  // bankWrite(0) -> Class counters or packed 16-bit (ox, oy, c_out) AER output
  val bw = io.bankWrite(0)
  bw.bank_id  := reqReg.wr_bank
  bw.rob_id   := reqReg.rob_id
  bw.group_id := reqReg.wr_group

  val wrData = WireDefault(0.U(128.W))
  when(state === sFlushAer) {
    wrData := Cat(
      aerOutBuf(7), aerOutBuf(6), aerOutBuf(5), aerOutBuf(4),
      aerOutBuf(3), aerOutBuf(2), aerOutBuf(1), aerOutBuf(0)
    )
  }.otherwise {
    switch(wrBeatIdx) {
      is(0.U) {
        wrData := Mux(
          emitAerOutReg,
          Cat(outputSpikes, 0.U(32.W), aerOutTotal, 0.U(32.W)),
          Cat(classCounts(3), classCounts(2), classCounts(1), classCounts(0))
        )
      }
      is(1.U) { wrData := Cat(classCounts(7), classCounts(6), classCounts(5), classCounts(4)) }
      is(2.U) { wrData := Cat(outputSpikes, 0.U(32.W), classCounts(9), classCounts(8)) }
    }
  }

  bw.io.req.valid     := state === sWriteOut || state === sFlushAer
  bw.io.req.bits.addr := Mux(state === sFlushAer, outBaseRow + 1.U + aerOutBeatIdx, outBaseRow + wrBeatIdx)
  bw.io.req.bits.data := wrData
  bw.io.req.bits.mask.foreach(_ := true.B)
  bw.io.resp.ready    := state === sWaitWrite || state === sWaitFlushAer || ((state === sWriteOut || state === sFlushAer) && bw.io.req.ready)

  when(bw.io.req.fire) {
    state := Mux(state === sFlushAer, sWaitFlushAer, sWaitWrite)
  }
  when(bw.io.resp.fire) {
    assert(bw.io.resp.bits.ok, "AerConvBall: bank write failed")
    when(state === sWaitFlushAer) {
      for (i <- 0 until 8) { aerOutBuf(i) := 0.U }
      aerOutCnt     := 0.U
      aerOutBeatIdx := aerOutBeatIdx + 1.U
      when(aerFlushFinal) {
        aerFlushFinal := false.B
        wrBeatIdx     := 0.U
        state         := sWriteOut
      }.otherwise {
        state := aerResumeState
      }
    }.otherwise {
      when(emitAerOutReg || wrBeatIdx === 2.U) {
        state := sComplete
      }.otherwise {
        wrBeatIdx := wrBeatIdx + 1.U
        state     := sWriteOut
      }
    }
  }

  io.cmdResp.valid       := state === sComplete
  io.cmdResp.bits.rob_id := reqReg.rob_id
  when(io.cmdResp.fire) { state := sIdle }

  io.status.idle    := state === sIdle
  io.status.running := state =/= sIdle
}
